"""Prove that a speed change to the trainer's own process computes exactly what the old code did.

    # 1. Once: run the trainer against real envs and record what the envs returned.
    python python_ai/tools/rollout_equivalence.py record --repo REPO --checkpoint CKPT --pool POOL_DIR \\
        --env-file ENV --deck-pool DECKS --out REC.pkl [--device cpu|mps] [--iters 2] [--envs 4] [--steps 50]
    # 2. For each checkout (before and after the change): replay those env outputs and fingerprint.
    python python_ai/tools/rollout_equivalence.py replay --repo REPO --recording REC.pkl ... --out FP.json
    # 3. Compare two fingerprints: identical files = identical computation.
    python python_ai/tools/rollout_equivalence.py compare FP_A.json FP_B.json

Why replay: the env workers are not reproducible run to run on the Mac (found 2026-12-06: under "spawn",
macOS's default, a worker's own torch/numpy/stdlib generators are not seeded by CLASH_SEED, and a seeded
run already differs at its first observation). The changes this guards (the rollout loop, the buffer, the
update) live in the trainer's process, so the tool feeds both checkouts the SAME recorded env outputs, in
order, through a stand-in for AsyncVectorEnv (actions are fingerprinted, not executed). With the trainer's
generators reseeded at the start, two checkouts that compute the same thing produce the same actions,
buffer rows, drained batches, update statistics, weights and optimizer state, bit for bit.

The fingerprint holds SHA-256 hashes of: every action sent to the envs, every buffer row as added, every
drained batch, every update's statistics, and at the end the network, the optimizer and (hx, cx). Imports
python_ai from --repo, so one script fingerprints two checkouts. Writes only beside --out (a scratch copy of
the checkpoint, the TensorBoard folder); the pool is read through per-file links.
"""
import argparse
import copy
import hashlib
import json
import os
import pickle
import shutil
import sys


def tensor_hash(t):
    t = t.detach().cpu().contiguous()
    h = hashlib.sha256(str((tuple(t.shape), str(t.dtype))).encode())
    h.update(t.reshape(-1).numpy().tobytes())
    return h.hexdigest()


def any_hash(obj):
    """Hash of tensors, arrays, dicts, lists and plain values, in a stable order."""
    import numpy as np
    import torch
    h = hashlib.sha256()

    def walk(x):
        if isinstance(x, torch.Tensor):
            h.update(tensor_hash(x).encode())
        elif isinstance(x, np.ndarray):
            h.update(str((x.shape, str(x.dtype))).encode())
            h.update(np.ascontiguousarray(x).tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                walk(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
        elif hasattr(x, "__dict__") and not isinstance(x, type):
            walk(vars(x))
        else:
            h.update(repr(x).encode())
    walk(obj)
    return h.hexdigest()


class ReplayEnvs:
    """AsyncVectorEnv's surface as the trainer uses it, answering from a recording."""

    def __init__(self, recording, actions_out):
        self._steps = list(recording["steps"])
        self._calls = {k: list(v) for k, v in recording["calls"].items()}
        self._actions = actions_out
        self._queued = None
        self.used_async = False

    def step(self, action):
        self._actions.append(any_hash(action))
        if not self._steps:
            raise RuntimeError("the recording has no more steps: record with at least as many iterations")
        return copy.deepcopy(self._steps.pop(0))

    def step_async(self, action):
        self.used_async = True
        self._queued = action

    def step_wait(self, timeout=None):
        action, self._queued = self._queued, None
        return self.step(action)

    def call(self, name, *a, **k):
        queue = self._calls.get(name)
        return copy.deepcopy(queue.pop(0)) if queue else None

    def close(self):
        pass


def build_trainer(args, scratch):
    os.makedirs(os.path.join(scratch, "ckpt"))
    os.makedirs(os.path.join(scratch, "art", "historical_checkpoints"))
    shutil.copyfile(args.checkpoint, os.path.join(scratch, "ckpt", "run_selfplay.pth"))
    for f in sorted(os.listdir(args.pool)):
        os.symlink(os.path.join(args.pool, f), os.path.join(scratch, "art", "historical_checkpoints", f))
    for line in open(args.env_file):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ[k] = v
    os.environ.update(CLASH_DECK_POOL=args.deck_pool, CLASH_DEVICE=args.device, CLASH_SEED=str(args.seed),
                      CLASH_NUM_ENVS=str(args.envs), CLASH_UPDATE_TIMESTEP=str(args.steps),
                      CLASH_SAVE_EVERY="1000000", CLASH_WEIGHTS=os.path.join(scratch, "ckpt", "run.pth"),
                      CLASH_LOGDIR=os.path.join(scratch, "tb"), CLASH_ARTIFACT_DIR=os.path.join(scratch, "art"),
                      PYTHONDONTWRITEBYTECODE="1")
    sys.path.insert(0, os.path.abspath(args.repo))
    import python_ai
    assert os.path.dirname(python_ai.__file__) == os.path.join(os.path.abspath(args.repo), "python_ai"), \
        f"imported {python_ai.__file__}, not {args.repo}"
    import python_ai.trainers.train_selfplay as tsp
    assert tsp.WEIGHT_PATH.startswith(scratch), tsp.WEIGHT_PATH
    trainer = tsp.Phase2Trainer()
    trainer.setup()
    return trainer


def iterate(trainer, n):
    for _ in range(n):
        trainer.collect_rollout()
        stats = trainer.run_update()
        trainer.log_update(stats)
        trainer.buffer.clear()
        trainer._hx, trainer._cx = trainer._hx.detach(), trainer._cx.detach()
        yield stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["record", "replay"])
    p.add_argument("--repo", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pool", required=True)
    p.add_argument("--env-file", required=True)
    p.add_argument("--deck-pool", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--recording")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps"])
    p.add_argument("--iters", type=int, default=2)
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--dump-net", help="replay: also save the final network state_dict here (to size a difference)")
    args = p.parse_args()
    scratch = os.path.splitext(os.path.abspath(args.out))[0] + "_scratch"
    shutil.rmtree(scratch, ignore_errors=True)
    trainer = build_trainer(args, scratch)
    from python_ai.rl.seeding import seed_everything

    if args.mode == "record":
        recording = {"obs0": copy.deepcopy(trainer._obs), "steps": [], "calls": {}}
        real_step, real_call = trainer.envs.step, trainer.envs.call

        def step(action):
            out = real_step(action)
            recording["steps"].append(copy.deepcopy(out))
            return out

        def call(name, *a, **k):
            out = real_call(name, *a, **k)
            recording["calls"].setdefault(name, []).append(copy.deepcopy(out))
            return out
        trainer.envs.step, trainer.envs.call = step, call
        for _ in iterate(trainer, args.iters):
            pass
        trainer.envs.close()
        pickle.dump(recording, open(args.out, "wb"))
        print(f"recorded {len(recording['steps'])} env steps to {args.out}")
        return

    recording = pickle.load(open(args.recording, "rb"))
    trainer.envs.close()                          # the real workers are not used in a replay
    actions, rows, drained, stats_hashes = [], [], [], []
    trainer.envs = ReplayEnvs(recording, actions)
    trainer._obs = copy.deepcopy(recording["obs0"])
    seed_everything(args.seed)                    # the trainer's generators from the same state in every checkout
    original_add, original_drain = trainer.buffer.add, trainer.buffer.drain

    def add(**row):
        rows.append({k: tensor_hash(v) for k, v in row.items()})
        return original_add(**row)

    def drain(*a, **k):
        out = original_drain(*a, **k)
        drained.append({name: tensor_hash(t) for name, t in out.items()})
        return out
    trainer.buffer.add, trainer.buffer.drain = add, drain
    for stats in iterate(trainer, args.iters):
        stats_hashes.append(any_hash(stats))
    fp = {"device": args.device, "actions": actions, "rows": rows, "drained": drained, "stats": stats_hashes,
          "episodes": trainer.episodes_completed, "net": any_hash(trainer.net.state_dict()),
          "optimizer": any_hash(trainer.optimizer.state_dict()), "hx_cx": any_hash([trainer._hx, trainer._cx])}
    print(f"stepped with step_async/step_wait (bookkeeping overlapped): {trainer.envs.used_async}")
    json.dump(fp, open(args.out, "w"), indent=1)
    if args.dump_net:
        from python_ai.rl.checkpointing import atomic_save
        atomic_save({k: v.detach().cpu() for k, v in trainer.net.state_dict().items()}, args.dump_net)
    print(f"fingerprint {args.out}: {len(actions)} steps, net {fp['net'][:12]}, optimizer {fp['optimizer'][:12]}")


def compare(a_path, b_path):
    """First difference between two fingerprints, or None."""
    a, b = json.load(open(a_path)), json.load(open(b_path))
    for key in ("actions", "rows", "drained", "stats"):
        for i, (x, y) in enumerate(zip(a[key], b[key])):
            if x != y:
                fields = [k for k in x if x[k] != y.get(k)] if isinstance(x, dict) else ""
                return f"{key}[{i}] differs {fields}"
        if len(a[key]) != len(b[key]):
            return f"{key}: {len(a[key])} vs {len(b[key])} entries"
    for key in ("episodes", "net", "optimizer", "hx_cx"):
        if a[key] != b[key]:
            return f"{key} differs"
    return None


if __name__ == "__main__":   # spawned workers import this file as __mp_main__
    if len(sys.argv) == 4 and sys.argv[1] == "compare":
        diff = compare(sys.argv[2], sys.argv[3])
        print("IDENTICAL" if diff is None else f"DIFFERENT: {diff}")
        sys.exit(0 if diff is None else 1)
    main()
