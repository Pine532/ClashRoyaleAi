"""A phase-2 rollout on MPS crosses between the CPU and the GPU only for what needs to (TODO 26, fix 2).

Profiled 2026-12-06 (runs/tools_scratch/profile_update.py): the MPS rollout spent about 1.8 s of its 4.6 s
on host-side work and transfers, with about 13 copies back from the GPU and 16 moves to it per step. The
host-side work (the coverage draw, the action sent to the envs, the per-step buffer fields, the play hook)
now reads CPU copies, and the small fields cross once per rollout when the buffer is drained.

Counted on a real Phase2Trainer with in-process envs, on MPS (skipped elsewhere: on a CPU-only machine
there is no transfer to count). Measured here, per step: 9.2 copies back and 12.0 moves before the change,
2.0 and 6.0 after (this net has no ability slots; the live deck's Hero adds its draw and action).
"""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")

from python_ai.rl.config import PPOConfig   # noqa: E402

TINY = PPOConfig(num_envs=2, update_timestep=30, bptt_chunk=15, num_minibatches=1, ppo_epochs=1,
                 save_every_episodes=10 ** 9, replay_every_episodes=10 ** 9)


@pytest.fixture
def phase2_mps(tmp_path, monkeypatch):
    import gymnasium as gym
    from python_ai.envs import selfplay_env
    from python_ai.models.net import MicroRoyaleNet
    from python_ai.rl import base_trainer
    from python_ai.rl.checkpointing import atomic_save, save_historical_snapshot
    from python_ai.trainers import league, train_selfplay

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CLASH_DEVICE", "mps")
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

    class Harness(train_selfplay.Phase2Trainer):
        def __init__(self):
            super().__init__(TINY)
            self.weight_path = str(tmp_path / "sp.pth")
            self.log_dir = str(tmp_path / "runs")

        def build_envs(self):
            return gym.vector.SyncVectorEnv(
                [lambda: selfplay_env.MicroRoyaleSelfPlayEnv({}) for _ in range(self.cfg.num_envs)])

    t = Harness()
    t.setup()
    assert t.device.type == "mps"
    yield t
    t.envs.close()


def test_the_rollout_moves_little_between_cpu_and_gpu(phase2_mps, monkeypatch):
    back, there = [0], [0]
    real_cpu, real_to = torch.Tensor.cpu, torch.Tensor.to

    def cpu(self, *a, **k):
        if self.device.type == "mps":
            back[0] += 1
        return real_cpu(self, *a, **k)

    def to(self, *a, **k):
        target = a[0] if a else k.get("device")
        if self.device.type == "cpu" and target is not None and "mps" in str(target):
            there[0] += 1
        return real_to(self, *a, **k)
    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    monkeypatch.setattr(torch.Tensor, "to", to)
    phase2_mps.collect_rollout()
    steps = TINY.update_timestep
    # Left per step: the card and placement draws (made on the CPU), the ability draw and its action;
    # moves: the observation, the two readiness masks, the two drawn actions, the episode mask.
    assert back[0] / steps <= 5, f"{back[0] / steps:.1f} copies back from the GPU per step"
    assert there[0] / steps <= 8, f"{there[0] / steps:.1f} moves to the GPU per step"
