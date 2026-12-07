"""Start worker processes with "spawn" on Linux, as macOS does by default.

Installed into the cloud venv's site-packages with a one-line clash_spawn_default.pth
(bootstrap.sh), so every interpreter of that venv runs it at startup: the trainer, its
AsyncVectorEnv workers, bench.py, h2h.py and the tests. No repository code changes.

Why: Linux's default is "fork", and a worker forked after the parent has started torch's
thread pool deadlocks in its first torch call. The container test (2026-12-06) caught it:
16 workers idle at 0% CPU in MicroRoyaleNet.__init__ -> _build_placement_legality
(python_ai/models/net.py:101), the parent waiting in AsyncVectorEnv._check_spaces. The
run was trained on macOS, where "spawn" is the default; with it, the trainer resumed
strictly at episode 226,659 and updated.
"""
import multiprocessing

try:
    multiprocessing.set_start_method("spawn")
except RuntimeError:        # already set in this interpreter
    pass
