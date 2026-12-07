# Phase 2 on an AWS GPU spot instance (g6.8xlarge): plan and costs

Status: **plan, nothing launched.** The scripts are in `tools/cloud/`, and nothing that bills per hour
starts without the user's OK (`--i-accept-costs`) and the GPU spot quota.

History:
- 2026-12-06: written for a Graviton (c8g.16xlarge).
- 2026-12-07: **the user switched it to a GPU instance for multi-day runs, and dropped the Graviton
  benchmark.** The container test and the profile below say why. The decisions are at the end and
  in docs/DECISIONS.md.

## Goal

The Minion Giant phase-2 run continues on one **g6.8xlarge** while the Mac is away: 1 NVIDIA L4
(24 GB), 32 vCPUs (16 cores), 128 GiB, x86_64, spot. It runs in whichever us-east region and zone is
cheapest. **$300 of credits should last about 10 days.** Spot interruptions are survived without
help, and the run can be checked and stopped from a phone.

## Why a GPU (what was measured)

- **The Mac:**
  - MPS: 446 updates/h (phase 2's 16.8 h; 16 envs x 250 steps);
  - CPU only: about 180-218 updates/h;
  - with fix 2 (TODO 26; bit-identical output), about +15% on MPS.
- **CPU-only Linux** (the container test, 18 cores): 135-180 updates/h at the best thread count.
- **On CPU, the update is 76-80% of the time,** and two thirds of that is convolution backward
  (9.9 s per update), which the Mac's GPU does about 10x faster. A Graviton would likely have
  missed the 250 updates/h floor.
- **g6.8xlarge prices** (third-party trackers, 2026-12-07):
  - on demand: $2.0144/h in both us-east regions;
  - spot, us-east-1: $0.91-1.72 over a recent day, averaging $1.25;
  - spot, us-east-2: one snapshot at $0.65.

  `aws_setup.sh pick-region` reads the live 24-hour history in both regions and keeps the cheaper.
- **The state to move:** 5.2 GB, almost all of it the 696-file opponent pool. The checkpoint is 23 MB.

## 1. Setup (`tools/cloud/bootstrap.sh`, run by the launch's user data)

| Step | What |
|---|---|
| Image | AWS's Deep Learning Base GPU AMI (Ubuntu 24.04, x86_64, NVIDIA driver installed), the newest at `init`; 150 GB gp3 root |
| Packages | build tools, CMake, Ninja, the AWS CLI for the machine's architecture; the clock set to America/New_York (the watchdog's grid is local time) |
| Code | the fork at `cloud/gpu-fix2` (626e502): `update/live-sync` plus fix 2 and its equivalence tool. As the user asked, the benchmark runs fix 2. The Mac's live run is unchanged. |
| Repo path | the Mac's path, taken from the state manifest, so every absolute path in the run's state stays valid |
| Build | Python 3.11 (uv), `pip install .` (engine and bindings), `requirements.txt` (PyPI's x86_64 torch 2.13 is a CUDA build), pytest 9.2, `verify_pyd.py`; worker processes start with `spawn`, as on the Mac (Linux's `fork` deadlocked them; the 2026-12-06 container test) |
| GPU gate | `nvidia-smi` must see the L4, and torch must reach it. If the wheel's CUDA is newer than the image's driver, the same torch from the cu128, then cu126 index is tried; otherwise the boot stops with an email |
| Tests | C++: exit 0, exactly one case failing as expected. Python: only the allowed failures (the arm64 compaction cases, the flaky `test_placement_hires`, the macOS-only `caffeinate` cases) |
| State | restored from S3, sha256 checked against the manifest (falls back to `.prev`), loaded once before anything starts |

On the Mac, `pack_state.sh` uploads the state. It refuses unless the run is paused (no trainer, no
watchdog, a pause record) and writes `MANIFEST.json` last.

## 2. Surviving spot interruptions

- **The group:** an Auto Scaling group (min 0, max 1) of g6.8xlarge, spot only,
  `price-capacity-optimized` across every zone of the region, with a **spot price ceiling of
  $1.20/h**. Above the ceiling AWS does not launch the instance, or interrupts it. Capacity
  rebalancing is off, so two instances never run at once.
- **S3 holds the run.** Every 10 minutes the checkpoint (from a staged copy), the pool (synced, never
  deleted from), the watchdog's state, the progress files and the runtime clock go up, with the
  manifest last. Versioning keeps 3 days of older copies.
- **On the two-minute notice,** `spot_guard.sh` runs `pause.sh`:
  1. stop the watchdog;
  2. stop the trainer (SIGINT saves the checkpoint);
  3. record the pause (it banks the update count and the training time);
  4. a final sync, then an email.

  A shutdown hook runs the same steps on any other shutdown.
- **The replacement resumes on its own:** it repeats setup, restores from S3, starts the trainer,
  and after `Resumed pipeline #2` starts `phase2_watchdog.py --resume`.
- **A machine lost without notice** is counted to its last sync; up to 10 minutes of training is
  lost.
- **Guards:**
  - a halted watchdog (a fault) is never resumed automatically;
  - a failed boot scales the group to 0;
  - an instance refuses the state while another instance that holds it is still running.

All of this passed the container test on arm64 (2026-12-06) and is re-run on x86_64 (below).

## 3. Cost guards (the user, 2026-12-07)

- **Budget alerts** at 20%, 50% and 80% of $300 ($60, $150, $240): AWS Budgets, not counting credits.
- **Runtime cap: 10 days (240 h) of total training-instance runtime,** across every interruption and
  replacement.
  - **The clock:** `RUNTIME.json` in S3 holds the base read at boot plus this machine's uptime, which
    is also what billing counts. Every sync writes it.
  - **On the instance:** `spot_guard.sh` checks it every minute. At 240 h it pauses the run cleanly,
    sets the group to 0 and shuts down.
  - **A boot past the cap** stops before training.
  - **AWS-side backstop:** `aws_setup.sh train` schedules the group to 0 (max 0) at the moment the
    remaining runtime would run out with no break. It works even if the instance's software fails.
    After long capacity gaps it can stop earlier than 240 h of runtime; `train` again extends it,
    recomputed from `RUNTIME.json`.
- **The spot ceiling of $1.20/h** keeps 240 h plus about $10 of disk, IP, S3 and alarms under $300.
- The benchmark instance is not counted in the cap: it ends itself, with a hard stop at 3 h.

## 4. The GPU benchmark (`aws_setup.sh bench --i-accept-costs`)

One spot g6.8xlarge, in the region's cheapest zone right now, under the price ceiling. It sets
itself up (about 35 minutes, including both test suites and the GPU gate), runs about 55 minutes,
emails `CLOUD_BENCH.md` with a **GO / NO-GO verdict**, and terminates.

| Part | What | Time |
|---|---|---|
| 1. Checks | `cuda_checks.py` on a short recorded rollout. It is aimed at the three ways the Mac's GPU went wrong (TODO L11): the same batch and weights through one PPO update at learning rate 0 on CPU and CUDA (losses must agree; CUDA's log-probs must reproduce the CPU-sampled ones, max \|ratio - 1\| < 1e-3, against the Mac's 4.8e-5 once fixed and 56 when broken; no skipped minibatch), run with PyTorch's default TF32 convolutions and with TF32 off; forward parity on the batch's observations; rollout draws inside the mask | about 5 min |
| 2. Throughput and faults | the Mac's 16 x 250 on CUDA with fix 2 for 30 min: updates/h and games/h after a 2-minute warm-up, GPU and CPU busy. Faults: non-finite skips, non-finite sampled log-probs, NaN or inf in an update line, Tracebacks, the trainer dying | 30 min |
| 3. Seed check | four known Mac scores re-measured (seeded deals differ across C++ libraries) | about 12 min |
| 4. Profile | `profile_update.py` on CUDA: the rollout/update split, top operators by CPU and GPU time | about 3 min |

**Go/no-go (the user):** GO only with **at least 250 updates/h and zero faults**, where faults are the
run's counters and the checks' findings. A NO-GO comes back with its numbers before anything else
is launched.

## Costs (estimates; the benchmark replaces the speed)

| Item | Estimate |
|---|---|
| Benchmark session (about 1.5 h of spot) | about $1.00-1.80; at most $3.60 (3 h hard stop at the $1.20 ceiling) |
| Training, 240 h, plus about $0.025/h for disk and IP and about $3 a month of S3 and alarms | $165 at $0.65/h, $250 at $1.00/h, $297 at the $1.20 ceiling |
| Bringing the run back to the Mac (5-10 GB out) | about $0.50-0.90, once |

| If the L4 manages | Updates in 10 days | $ per 1,000 updates at $0.65/h | at $1.20/h |
|---|---|---|---|
| 250/h (the floor) | 60,000 | $2.60 | $4.80 |
| 500/h | 120,000 | $1.30 | $2.40 |
| 800/h | 192,000 | $0.81 | $1.50 |

For scale: phase 2 had done about 7,900 updates by 2026-12-06 23:37.

## 5. Checking from a phone, with the Mac closed

Nothing depends on the Mac once the run is in the cloud.

- **Email alerts** (an SNS topic; you type the address once during `init`, and it is not saved in
  any file). You get an email:
  - when the run resumes;
  - with every benchmark row (rung 3, rung 10 and head-to-head, every 6 h);
  - for every watchdog note: the 24-hour decision, two rung-10 scores in a row below 130, any halt;
  - for every pause or spot interruption, and for any failed boot;
  - when spend passes 20%, 50% and 80% of $300, that is $60, $150 and $240 (AWS Budgets, not counting credits);
  - from a dead-man alarm, if no sync arrives for 30 minutes (the instance died, or no spot
    capacity is available).
- **The AWS Console mobile app:**
  - CloudWatch: the `Clash` metrics (Episode, TrainedHours, TrainerRunning) and the alarm;
  - EC2: the instance's state;
  - Billing: spend against the credits.
- **Hands-on from the phone browser** (no SSH port is open):
  - AWS console, then Systems Manager, then Session Manager, gives a shell on the instance:
    `tail /Users/.../runs/HOURLY_STATUS.md`, or `sudo /opt/clash/pause.sh "from my phone"`;
  - to stop billing, set the Auto Scaling group `clash-train-asg` to 0.

## Decisions (the user, 2026-12-07): a GPU instance for multi-day runs

1. **The instance:** g6.8xlarge (1 L4, 32 vCPUs, x86) on spot, in the cheapest us-east region and
   zone. The Graviton benchmark is skipped.
2. **The setup:** x86 + CUDA (the Deep Learning GPU image, CUDA torch, `CLASH_DEVICE=cuda`). Tested
   locally first in an x86 container; CUDA itself only on the instance.
3. **The paid benchmark:** on the g6.8xlarge, with the profiler. It measures updates/h at the
   Mac's 16 x 250 with fix 2 included, and runs a short check for non-finite values on CUDA (the
   Mac's GPU turned up three bugs, so some are expected).
4. **Go/no-go for a long run:** at least 250 updates/h and zero faults. Alerts stay at 20/50/80% of
   $300. A hard stop after 10 days of total runtime keeps it inside the credits.
5. Tonight's Mac run is not touched. Nothing launches without the user's OK and the GPU quota.

The decisions of 2026-12-06 below still hold where the GPU plan does not replace them. The update
shape and the 250/h floor now apply to the GPU benchmark.

## Decisions (the user, 2026-12-06)

1. **Credits:** $300, not $500. The budget alerts and every estimate here use $300.
2. **Access:** an IAM user, never the root account. The instance reaches S3 through its instance
   role, so no access key is ever on the machine or in the repository.
   - An IAM user with only EC2 and S3 access cannot pass a role to an instance, or set up the email
     and budget alerts.
   - You create the role once in the console (next section). `tools/cloud/iam_user_policy.json` is
     the extra policy for the IAM user. It contains no account ID, and its statements are named for
     what they enable.

## The instance role (made once by you, in the console)

**Why not by script:** a first draft let the IAM user write the role's inline policy
(`iam:PutRolePolicy`), and that cannot be limited. IAM has no condition on a policy's content,
so the user could have written `"Action": "*"` into a `clash-train-*` role and launched an
instance with it. Creating roles (`iam:CreateRole`) was a second hole: a new role's trust policy
could name the user, who could then assume it directly. So the user now gets no IAM write at
all, only `iam:PassRole` on this one role, for EC2.

**Steps, with the identity you use to manage IAM:**

1. IAM → Roles → **Create role** → Trusted entity: *AWS service*, use case *EC2* → Next.
2. Permissions: tick **AmazonSSMManagedInstanceCore** (the shell from your phone) → Next.
3. Role name **`clash-train-role`**, exactly → Create role. The console also creates the instance
   profile of the same name.
4. Open the role → Add permissions → **Create inline policy** → JSON: paste
   `tools/cloud/instance_role_policy.json` → name it `clash-train-access` → Create.
5. IAM → Users → your IAM user → Add permissions → **Create inline policy** → JSON: paste
   `tools/cloud/iam_user_policy.json` → name it `clash-train-operator` → Create.

**What the role can do:**

- read and write objects in `clash-train-*` buckets (no delete);
- publish to the `clash-train-*` alert topic;
- write metrics in the `Clash` namespace only;
- two read-only EC2 lookups;
- set the `clash-train-asg` group's size (a failed boot sets it to 0);
- plus the managed Session Manager policy.

**What the user policy adds to EC2 + S3:**

- `iam:PassRole` on `clash-train-role` only, and only to EC2. Launching with any other role is refused.
- read-only checks of that role;
- the alert topic, the budget (no budget actions), and the heartbeat alarm, whose only allowed
  action is the alert topic;
- the `clash-train-asg` group;
- Session Manager and Run Command on instances tagged `Name=clash-train`.
- An explicit **Deny** on retagging an existing instance to `Name=clash-train`, so Session Manager
  and Run Command reach only instances that got the tag at launch. Those carry `clash-train-role`
  or no role.

**Check before relying on it:** in IAM → Policy simulator, select your IAM user:

- `iam:PutRolePolicy`, `iam:CreateRole` and `iam:AttachRolePolicy` should be **denied**;
- `iam:PassRole` on any other role should be **denied**;
- `iam:PassRole` on `clash-train-role` should be **allowed**.

These policies have not been run against AWS from here: there is no account access.
3. **The benchmark** (about $1.10) is approved once the container test passes and the spot vCPU
   quota (64 vCPUs for one c8g.16xlarge) is approved.
4. **After the benchmark:**
   - **Update shape:** keep 16 x 250 unless 40 x 100 or 80 x 50 is at least 25% faster in
     updates/hour; a switch is recorded in DECISIONS. No 64 x 250 before the 24-hour decision.
   - **The 24-hour rule** counts the 7 h 10 min still owed as **3,200 updates** (25,806 s at the
     Mac's 7,514 updates / 60,594 s). It applies at the first benchmark at or after phase-2 update
     10,714. This is in the watchdog state (`decision_updates`), and the watchdog counts updates
     per segment log across pauses.
   - **Speed floor:** if even the best setup is under 250 updates/hour, no long run starts. Instead
     a report comes back with a price estimate for a GPU instance with many CPU cores.

## Order of operations

1. On the Mac (you): create the instance role and attach the user policy (section "The instance
   role"). The user policy gained two Auto Scaling actions on 2026-12-07 for the scheduled stop, so
   re-paste it if it was attached earlier. Then `brew install awscli`, sign in as the IAM user, and
   confirm that the credits cover EC2 spot. Quota: "All G and VT Spot Instance Requests" at least 32
   vCPUs.
2. `tools/cloud/aws_setup.sh pick-region` (read-only), then `aws_setup.sh init` (free resources only).
3. `tools/cloud/aws_setup.sh upload`: 5.2 GB. The Mac must stay awake: about 7 min at 100 Mbit/s,
   35 min at 20.
4. **OK needed:** `aws_setup.sh bench --i-accept-costs`, then read the emailed GO / NO-GO.
5. **OK needed, after a GO:** `aws_setup.sh train --i-accept-costs` (it schedules the runtime cap). From then on the cloud
   holds the run: do not resume it on the Mac. Bring it home with `aws_setup.sh pause`, then
   `aws_setup.sh fetch`.

## The container test (2026-12-06, free)

`tools/cloud/test/run_container_test.sh` runs `bootstrap.sh` unchanged on Ubuntu 24.04 arm64 with
systemd, in Docker on the Mac. A stand-in AWS CLI maps S3 onto a local folder that
`pack_state.sh --to-dir` filled from the real paused run.

**It found three problems that would each have cost a paid boot, now fixed:**

1. **The C++ test build picked Ubuntu's Python 3.12, which has no headers.** CMake is now pointed
   at the venv's 3.11, as the README's activated venv does on the Mac.
2. **`test_mac_training_device_default.py` fails on Linux** because it runs `mac_training.sh start`,
   which needs macOS's `caffeinate`. The file is allowed, with that reason, in `cloud.conf`. The
   cloud starts the trainer with `trainer.sh`; the watchdog uses only `status` and `stop`.
3. **The trainer hung for good on Linux.** Linux starts worker processes with `fork`, and a forked
   worker deadlocks in its first torch call. py-spy showed all 16 idle in
   `MicroRoyaleNet.__init__` → `_build_placement_legality`.
   - The Mac uses `spawn`, and so does the cloud venv now, through `clash_spawn_default.py` and a
     `.pth` line. No repository code changes.
   - With it, the trainer resumed strictly at episode 226,659.

**Then, all passing:**

- C++: 1,005 cases, exactly 1 failing as expected.
- Python: 1,074-1,075 passed. The only failures were the allowed ones: the 3 caffeinate cases, 1
  compaction case, and once the flaky `test_placement_hires`.
- The failure path: the alert, the group set to 0, the log upload, a scheduled poweroff.
- Boot, then a manual pause (about a second):
  - the save at episode 226,891, the pause record (7,522 updates, 61,181 s) and a paused manifest;
  - boot 2 resumed from exactly that checkpoint and count.
- A machine lost without notice: boot 3 counted it to its last sync (7,539 updates) and resumed
  from the synced checkpoint (episode 227,391). The one unsynced update was lost, as designed.
- The thread finding above.

**Not covered by the test:**

- AWS itself: the instance role, spot notices, the Auto Scaling group, SNS, CloudWatch, Budgets.
- Graviton's speed.
- The time zone works in the container.
- The container's clock ran 5 h ahead once (an OrbStack glitch); EC2 instances are synced to
  Amazon's time service.

## The x86 container test (2026-12-07, free)

The same `bootstrap.sh` on Ubuntu 24.04 **x86_64** (OrbStack, under Rosetta), capped at 6 CPUs so the
live Mac run kept most of the machine. The fake S3 was built from frozen copies (the Nov 23 11:41
checkpoint, the Nov 23 pause record), because `pack_state.sh` rightly refuses while the trainer runs.
The container has no GPU: its instance file says `EXPECT_GPU=0` and trains on the CPU with 4 envs.

**Passed:**
- the x86 build: the engine, PyPI's x86 CUDA torch wheel, `verify_pyd.py`;
- the C++ suite: 1,005 cases, exactly 1 failing as expected;
- restore, strict resume (no `Architecture changed` line), watchdog `--resume`, a sync writing
  `RUNTIME.json` and the manifest.

**Two x86-only Python failures, investigated and allowed in `cloud.conf` with their reasons:**
- `test_migrated_net_is_inert_on_the_old_ids`: the migration tool demands a bit-exact 0. x86's BLAS
  rounds a zero-padded matmul 1 ulp differently (5.96e-8); it is exactly 0 on the Mac, and the cloud
  never migrates.
- `test_the_action_space_is_NOT_empty_below_the_bankruptcy_floor`: flaky by design, 1 in 70 (an
  unseeded opening hand of the 2.6 deck can hold only its four >2-elixir cards). It passed 3 of 3 alone.

**The runtime cap, forced to fire:** the guard paused the run cleanly (the pause recorded as "the
240-hour runtime cap"), set the group to 0, sent the email and scheduled the shutdown.
`RUNTIME.json` then read over the limit, so the next boot refuses. In a container `/proc/uptime` is
the VM's, so the clock's absolute value there is meaningless; on EC2 it is the instance's.

**`cuda_checks.py` in its CPU-against-CPU control mode** (the same machinery; it must agree exactly):
- one update at lr 0: loss difference 0.0, no skipped minibatch;
- forward outputs identical, masks included;
- 0 masked draws in 32,000;
- ratio deviation 6.2e-5. That is the batched update against the step-by-step rollout; the Mac
  measured 1.5-3.1e-5 on CPU and 4.8e-5 on MPS, against a 1e-3 threshold and 56 when broken.
- It found one bug in itself: a crash when `nvidia-smi` is absent. Fixed.

**Not covered:** CUDA itself (the L4, the driver, CUDA torch's kernels), the fallback torch install,
real spot interruptions, AWS APIs. Those are what the paid benchmark checks first.

