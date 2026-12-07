"""GPU checks for the cloud benchmark (2026-12-07), aimed at the three ways the Mac's GPU went wrong (TODO L11):

1. a kernel computing wrong numbers: MPS Conv2d on a strided view gave a critic loss of 4.58 instead of 0.220,
   and log-prob ratios off by up to 56;
2. device mixing outside the network: a crash. The benchmark's training run catches that one;
3. the sampler drawing zero-probability actions: non-finite log-probs, then skipped minibatches.

Checks:
  (a) the environment: torch, CUDA, cuDNN, the driver, the GPU, the TF32 switches;
  (b) one PPO update at learning rate 0 on the same rollout batch and weights, on the CPU and on CUDA (the Mac's
      L11 check): the losses must agree, no minibatch may be skipped, and CUDA's log-probs must reproduce the
      CPU-sampled ones (max |ratio - 1| was 4.8e-5 on the Mac once fixed, 56 when broken). Run twice: with
      PyTorch's default (TF32 convolutions on) and with TF32 off;
  (c) forward parity on the batch's observations: card logits, placement maps, values;
  (d) draws stay inside the mask: rollout sampling (rl/sampling.py) on CUDA placement logits, and, for the
      record only, torch's own CUDA multinomial.

    venv/bin/python cuda_checks.py --repo REPO --checkpoint CKPT --pool POOL --env-file ENV --deck-pool DECKS \\
        --recording REC.pkl --out OUT.json

The batch comes from replaying a recording (python_ai/tools/rollout_equivalence.py record) through a CPU trainer.
Exit 0 if every check passes, 1 on any finding. Writes only under a scratch folder beside OUT.
"""
import argparse
import copy
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import types

RATIO_DEV_MAX = 1e-3       # the Mac, once fixed: 4.8e-5; broken: 56
LOSS_REL_MAX = 1e-3        # TF32 convolutions round to 10 mantissa bits; float32 agrees to ~1e-6
LOGIT_ABS_MAX = 1e-2


def to(x, device):
    import torch
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, dict):
        return {k: to(v, device) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to(v, device) for v in x)
    return x


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def main():
    p = argparse.ArgumentParser()
    for a in ("--repo", "--checkpoint", "--pool", "--env-file", "--deck-pool", "--recording", "--out"):
        p.add_argument(a, required=True)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--test-device", default="cuda", choices=["cuda", "cpu"],
                   help="cpu: the control. The same machinery CPU against CPU must agree exactly (container test)")
    args = p.parse_args()
    findings, report = [], {}

    spec = importlib.util.spec_from_file_location(
        "rollout_equivalence", os.path.join(args.repo, "python_ai", "tools", "rollout_equivalence.py"))
    req = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(req)
    recording = pickle.load(open(args.recording, "rb"))
    n_envs = len(recording["obs0"])
    ns = types.SimpleNamespace(repo=args.repo, checkpoint=args.checkpoint, pool=args.pool, env_file=args.env_file,
                               deck_pool=args.deck_pool, device="cpu", seed=args.seed, envs=n_envs,
                               steps=len(recording["steps"]) // 2)
    scratch = os.path.splitext(os.path.abspath(args.out))[0] + "_scratch"
    import shutil
    shutil.rmtree(scratch, ignore_errors=True)
    cpu = req.build_trainer(ns, scratch)
    import torch
    import python_ai.trainers.train_selfplay as tsp
    from python_ai.rl.seeding import seed_everything
    from python_ai.rl.sampling import sample_categorical

    # (a) the environment
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True)
    except FileNotFoundError:
        smi = types.SimpleNamespace(stdout="", stderr="nvidia-smi not found")
    report["environment"] = {
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(), "nvidia_smi": smi.stdout.strip() or smi.stderr.strip(),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "tf32_matmul_default": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn_default": torch.backends.cudnn.allow_tf32}
    dev = args.test_device
    if dev == "cuda" and not torch.cuda.is_available():
        findings.append("CUDA is not available to torch")
        return finish(args.out, report, findings)

    # (b) one update at lr 0: the batch from a CPU rollout over the recorded env outputs
    cpu.envs.close()
    cpu.envs = req.ReplayEnvs(recording, [])
    cpu._obs = copy.deepcopy(recording["obs0"])
    seed_everything(args.seed)
    cpu.collect_rollout()
    for g in cpu.optimizer.param_groups:
        g["lr"] = 0.0
    captured = {}
    real_update = cpu.updater.update

    def capture(*a, **k):
        captured["a"], captured["k"] = copy.deepcopy(a), copy.deepcopy(k)
        return real_update(*a, **k)
    cpu.updater.update = capture
    stats_cpu = cpu.run_update()
    batch = captured["a"][0]

    os.environ["CLASH_DEVICE"] = dev
    gpu = tsp.Phase2Trainer()
    gpu.setup()
    gpu.envs.close()
    assert gpu.device.type == dev, gpu.device
    keys = ("actor_loss", "critic_loss", "entropy", "total_loss", "clip_frac", "aux_ce")
    report["update_at_lr0"] = {"cpu": {k: getattr(stats_cpu, k) for k in keys + ("ratio_dev_first", "nonfinite_skips")}}
    for label, tf32 in (((dev + "_tf32_default", None), (dev + "_tf32_off", False)) if dev == "cuda" else (("cpu_control", None),)):
        gpu.net.load_state_dict(cpu.net.state_dict())
        fresh = torch.load(args.checkpoint, map_location=dev, weights_only=False)["optimizer"]
        gpu.optimizer.load_state_dict(fresh)
        for g in gpu.optimizer.param_groups:
            g["lr"] = 0.0
        saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
        if tf32 is not None:
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
        s = gpu.updater.update(*to(captured["a"], dev), **to(captured["k"], dev))
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved
        row = {k: getattr(s, k) for k in keys + ("ratio_dev_first", "nonfinite_skips")}
        row["worst_loss_rel_diff"] = max(rel(getattr(s, k), getattr(stats_cpu, k)) for k in keys)
        report["update_at_lr0"][label] = row
        if s.nonfinite_skips:
            findings.append(f"{label}: {s.nonfinite_skips} minibatches skipped as non-finite")
        if not (s.ratio_dev_first <= RATIO_DEV_MAX):
            findings.append(f"{label}: CUDA log-probs miss the CPU-sampled ones, max |ratio-1| {s.ratio_dev_first:.3g}")
        if not (row["worst_loss_rel_diff"] <= LOSS_REL_MAX):
            findings.append(f"{label}: a loss differs from the CPU's by {row['worst_loss_rel_diff']:.3g} (relative)")

    # (c) forward parity on the batch's observations, (d) draws inside the mask
    obs = batch["obs"].reshape(-1, batch["obs"].shape[-1])[:64]
    cards = batch["card_actions"].reshape(-1)[:64]
    out = {}
    for name, net, d in (("cpu", cpu.net, "cpu"), ("test", gpu.net, dev)):
        with torch.no_grad():
            o = obs.to(d)
            f, e, sp, hi = net.extract_features_hires(o)
            h = (torch.zeros(len(o), 256, device=d), torch.zeros(len(o), 256, device=d))
            card_logits, _, _, value, (hx, _) = net.step_lstm_and_card(f, h, net.affordability_mask(o))
            place = net.placement_given_card(hx, e, cards.to(d), o, sp, hires_map=hi)
        out[name] = (card_logits.cpu(), place.cpu(), value.cpu(), place)
    par = {}
    for i, label in enumerate(("card_logits", "placement_logits", "values")):
        a, b = out["cpu"][i], out["test"][i]
        same_mask = torch.equal(torch.isfinite(a), torch.isfinite(b))
        fin = torch.isfinite(a) & torch.isfinite(b)
        par[label] = {"same_masked_entries": same_mask, "max_abs_diff": (a[fin] - b[fin]).abs().max().item(),
                      "max_abs": a[fin].abs().max().item()}
        if not same_mask or par[label]["max_abs_diff"] > LOGIT_ABS_MAX:
            findings.append(f"forward {label}: CPU and {dev} differ (masks equal {same_mask}, max |diff| "
                            f"{par[label]['max_abs_diff']:.3g})")
    report["forward_parity"] = par

    logits = out["test"][3]
    masked = ~torch.isfinite(logits)
    bad = raw_bad = draws = 0
    for _ in range(500):
        idx = sample_categorical(logits)
        bad += int(masked.gather(1, idx.view(-1, 1)).sum())
        raw = torch.multinomial(torch.softmax(logits, -1), 1)
        raw_bad += int(masked.gather(1, raw).sum())
        draws += len(idx)
    report["sampling"] = {"draws": draws, "rollout_sampler_masked_draws": bad, f"torch_{dev}_multinomial_masked_draws": raw_bad}
    report["test_device"] = dev
    if bad:
        findings.append(f"the rollout sampler drew {bad} masked placement cells in {draws} draws")
    return finish(args.out, report, findings)


def finish(out, report, findings):
    report["findings"] = findings
    json.dump(report, open(out, "w"), indent=1, default=str)
    print(json.dumps(report, indent=1, default=str))
    print("CUDA CHECKS: " + ("PASS" if not findings else "FINDINGS: " + "; ".join(findings)))
    return 0 if not findings else 1


if __name__ == "__main__":   # spawned workers import this file as __mp_main__
    sys.exit(main())
