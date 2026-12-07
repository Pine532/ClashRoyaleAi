"""Phase 2 books each step while the workers play the next one (TODO 26, fix 1).

Profiled 2026-12-06: the workers stepped for about 1.2 s of each 4.6 s MPS rollout while the trainer waited,
and the trainer's per-step bookkeeping (shaping, the buffer row, the hooks) ran while the workers waited.
Now phase 2 sends step t (step_async), books step t-1, then collects step t (step_wait). The order of every
random draw, row and update is unchanged: python_ai/tools/rollout_equivalence.py replays give identical
actions, rows, updates and weights on CPU and MPS. Phase 1 stays synchronous: its episode hook calls the
envs (the curriculum stage), which cannot happen while a step is in flight.
"""
import gymnasium as gym
import pytest

from python_ai.rl.config import PPOConfig

TINY = PPOConfig(num_envs=2, update_timestep=12, bptt_chunk=6, num_minibatches=1, ppo_epochs=1,
                 save_every_episodes=10 ** 9, replay_every_episodes=10 ** 9)


class AsyncLike:
    """A SyncVectorEnv with AsyncVectorEnv's step_async/step_wait, recording the calls."""

    def __init__(self, inner, events):
        self.inner, self.events, self._queued = inner, events, None

    def step_async(self, action):
        self.events.append("send")
        self._queued = action

    def step_wait(self, timeout=None):
        self.events.append("collect")
        action, self._queued = self._queued, None
        return self.inner.step(action)

    def step(self, action):
        self.events.append("step")
        return self.inner.step(action)

    def __getattr__(self, name):
        return getattr(self.inner, name)


@pytest.fixture
def phase2(tmp_path, monkeypatch):
    from python_ai.envs import selfplay_env
    from python_ai.models.net import MicroRoyaleNet
    from python_ai.rl import base_trainer
    from python_ai.rl.checkpointing import atomic_save, save_historical_snapshot
    from python_ai.trainers import league, train_selfplay

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLASH_DEVICE", "cpu")
    monkeypatch.setenv("CLASH_WEIGHTS", str(tmp_path / "w.pth"))
    monkeypatch.setenv("CLASH_LOGDIR", str(tmp_path / "runs"))
    monkeypatch.setattr(base_trainer, "run_path", lambda name: str(tmp_path.joinpath(*name.split("/"))))
    pool = tmp_path / "hc"
    pool.mkdir()
    monkeypatch.setattr(base_trainer, "HISTORICAL_CHECKPOINT_DIR", str(pool))
    monkeypatch.setattr(league, "HISTORICAL_CHECKPOINT_DIR", str(pool))
    boot = tmp_path / "model_weights.pth"
    atomic_save({"model": MicroRoyaleNet(num_ability_slots=0).state_dict()}, str(boot))
    monkeypatch.setattr(train_selfplay, "BOOTSTRAP_FROM_PATH", str(boot))
    monkeypatch.setattr(train_selfplay, "WEIGHT_PATH", str(tmp_path / "sp.pth"))
    save_historical_snapshot(MicroRoyaleNet(num_ability_slots=0), 1, "pipeline1", directory=str(pool))
    events = []

    class Harness(train_selfplay.Phase2Trainer):
        def __init__(self):
            super().__init__(TINY)
            self.weight_path = str(tmp_path / "sp.pth")
            self.log_dir = str(tmp_path / "runs")

        def build_envs(self):
            return AsyncLike(gym.vector.SyncVectorEnv(
                [lambda: selfplay_env.MicroRoyaleSelfPlayEnv({}) for _ in range(self.cfg.num_envs)]), events)

    t = Harness()
    t.setup()
    original_add = t.buffer.add

    def add(**row):
        events.append("book")
        return original_add(**row)
    t.buffer.add = add
    yield t, events
    t.envs.close()


def test_phase2_books_each_step_while_the_next_one_is_played(phase2):
    trainer, events = phase2
    trainer.collect_rollout()
    T = TINY.update_timestep
    assert "step" not in events, "phase 2 stepped synchronously"
    # send(0) collect(0), then for t >= 1: send(t) book(t-1) collect(t); finally book(T-1).
    assert events == ["send", "collect"] + ["send", "book", "collect"] * (T - 1) + ["book"]
    assert len(trainer.buffer) == T


def test_phase1_stays_synchronous():
    from python_ai.rl.base_trainer import BaseTrainer
    from python_ai.trainers.train import Phase1Trainer
    from python_ai.trainers.train_selfplay import Phase2Trainer
    assert BaseTrainer.defer_step_bookkeeping is False
    assert Phase1Trainer.defer_step_bookkeeping is False, "phase 1's episode hook calls the envs"
    assert Phase2Trainer.defer_step_bookkeeping is True
