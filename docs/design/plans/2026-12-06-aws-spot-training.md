# Phase 2 on an AWS Graviton spot instance: plan and costs

Status: **plan, nothing launched** (2026-12-06). The scripts are in `tools/cloud/`. Nothing that
bills per hour starts without the user's OK (`--i-accept-costs`). The user's decisions of 2026-12-06
are in the last sections and in docs/DECISIONS.md.

## Goal

The paused Minion Giant phase-2 run (episode 226,659, 16 h 49 min 54 s of phase-2 training)
continues on a `c8g.16xlarge` spot instance while the Mac is away, with **$300** of AWS credits.
Spot interruptions are survived without help, and the run can be checked and stopped from a phone.

## What was measured before writing this

- **The Mac's GPU matters.** Same checkpoint, same config (16 envs x 250 steps):
  - MPS: 446 updates/h and 13,467 games/h (phase 2's 16.8 h, 2026-11-22/23);
  - CPU only: about 180 updates/h and 5,500 games/h (a 7-minute probe on scratch copies, 2026-12-06).

  The instance has no GPU, so it could be slower per update than the Mac. Its 64 cores can
  run more games at once, which helps only if the update itself is not the bottleneck.
  Measuring that is the benchmark's job (part 3).
- **Spot prices** for c8g.16xlarge in us-east-1, from third-party trackers (Holori, Devzero,
  Vantage), read 2026-12-06:
  - spot: about $0.65 to $0.92 an hour over a recent day, with spikes to about $1.12;
  - on demand: $2.552 an hour;
  - interruption frequency: listed at 5-10%.

  `CLOUD_BENCH.md` records the live price at launch.
- **The state to move:** 5.2 GB, almost all of it the 696-file opponent pool
  (`historical_checkpoints/`). The checkpoint is 23 MB.

## 1. Setup (`tools/cloud/bootstrap.sh`, run by the launch's user data)

| Step | What |
|---|---|
| Packages | build tools, CMake, Ninja, the AWS CLI; the clock set to America/New_York (the watchdog's 6-hour grid is local time) |
| Code | clone the fork at `2770cff`, the run's own code. Only docs have changed since the run started on `3ec649e`. |
| Repo path | the Mac's path, taken from the state manifest, so every absolute path in the run's state stays valid. No personal path goes into the public fork. |
| Build | Python 3.11 (uv), `pip install .` (engine and bindings), `python_ai/requirements.txt` (torch 2.13 arm64 CPU wheel), `verify_pyd.py` |
| Tests | C++: exit 0 and exactly one case failing as expected. Python: only the 3 known arm64 compaction cases and the flaky `test_placement_hires` may fail. Any other failure stops the boot and sends an email. |
| State | restored from S3; the checkpoint's sha256 is checked against the manifest (falls back to `.prev`) and the checkpoint is loaded once before anything starts |

On the Mac, `tools/cloud/pack_state.sh` uploads that state. It refuses unless the run is paused:
no trainer, no watchdog, and a pause record holding the training clock. It writes `MANIFEST.json` last.

## 2. Surviving spot interruptions

- **One instance, any of three Graviton types.** An Auto Scaling group (min 0, max 1) uses spot
  only, `price-capacity-optimized`, across every availability zone: c8g.16xlarge, c7g.16xlarge,
  m8g.16xlarge. Capacity rebalancing is off, so two instances never run at once.
- **S3 holds the run.** The instance disk is disposable. Every 10 minutes the checkpoint (from a
  staged copy), the pool (synced, never deleted from), the watchdog's state and the progress files
  go up, then the manifest last. Versioning keeps 3 days of older copies.
- **On the two-minute notice,** `spot_guard.sh` runs `pause.sh`, the same sequence as the Mac pause
  on 2026-11-23:
  1. stop the watchdog;
  2. stop the trainer (SIGINT saves the checkpoint);
  3. record the pause, which adds this machine's training time to the 24-hour clock;
  4. a final sync, then an email.

  A shutdown hook runs the same steps on any other shutdown (console, scale to 0).
- **The replacement resumes on its own.** The group launches a new instance, which repeats
  setup, restores from S3 and starts the trainer. Once the trainer logs `Resumed pipeline #2`
  (with no `Architecture changed` line), it starts `phase2_watchdog.py --resume`.
- **A machine lost with no notice** (rare) is counted up to its last sync, which is also where its
  checkpoint and pool stop. Up to 10 minutes of training is lost.
- **Guards:**
  - a halted watchdog (a fault) is never resumed automatically;
  - a failed boot scales the group to 0 rather than relaunching forever;
  - an instance refuses the state while another instance that holds it is still running.
- **The watchdog** (`runs/tools_scratch/phase2_watchdog.py`, edited 2026-12-06) gained
  `--record-pause`. Its training clock now adds up across any number of pauses and machines.
  `--resume` now compares start times, not pids, because a new machine can reuse a pid.
  Checked in scratch: two pauses add up to the second, a reused pid is accepted, and a trainer
  started before the pause is refused.

## 3. The 1-hour benchmark (`aws_setup.sh bench --i-accept-costs`)

One spot c8g.16xlarge. It sets itself up (about 30 minutes, including both test suites), runs
the hour, emails `CLOUD_BENCH.md`, and terminates. A hard stop at 2.5 h caps the bill.
Every arm trains a scratch copy; the run's own state is never advanced.

**First, a thread sweep (3 x 6 min):** the Mac's 16 x 250 at `OMP_NUM_THREADS` 2, 4 and 8.
Torch otherwise uses one thread per core, and in the container test (18 cores) that default was
3.7x slower than 4 threads: 42 against 154 updates/h, with 108 at 8. The learner's small matrices
lose more to thread overhead than they gain. The thread count changes how the work is split, not
what is computed.

**Then the other setups at the sweep's best thread count (3 x 9 min):**

| Arm | Envs x steps | Rows per update | Why |
|---|---|---|---|
| A | 16 x 250 | 4,000 | the Mac's exact config: updates directly comparable (measured in the sweep) |
| B | 40 x 100 | 4,000 | same update; more games at once, shorter rollouts |
| C | 80 x 50 | 4,000 | same update; the most games at once (50 = the BPTT chunk, the minimum) |
| D | 64 x 250 | 16,000 | "scaled to 64 cores" literally: 4x the data per update, which changes the training |

- **What each arm reports:** the first 2 minutes are not counted. Each arm reports updates/h,
  games/h, CPU busy, dollars per 1,000 updates and per 100,000 games at the spot price read at
  the start, and the Mac's numbers beside them.
- **Profile, about 3 minutes (the user's addition, 2026-12-06):** `runs/tools_scratch/profile_update.py` on
  a scratch copy at the sweep's best thread count. The emailed report then shows where an iteration's time
  goes on Graviton (rollout against update, and the top torch operators), so a miss against the 250/h
  floor comes with its cause. On the Mac's CPU, convolution backward was two thirds of the update (TODO 26).
- **Seed check, about 12 minutes:** seeded deals differ between the Mac's and Linux's C++ libraries,
  so cloud benchmark rows are fresh games, not replays of the Mac's. Four known Mac scores are
  re-measured:
  - the start copy at rung 10 (144/200) and at rung 3 (181/200);
  - Monday 11:41's copy at rung 10 (116/200);
  - the start copy against itself (0.535).

## Costs (estimates; the benchmark replaces them with measurements)

| Item | Estimate |
|---|---|
| Benchmark session (about 1.5 h of spot) | about $1.10; at most about $2.80 with the 2.5 h hard stop |
| Training, spot at $0.65-0.92/h, plus $0.02/h for disk and public IP | $16-23 per day |
| Up to the 24-hour decision: the 3,200 updates still owed | about $10 at 250 updates/h, $13 at 180/h |
| Fixed: S3 (about 6 GB + 3 days of versions), CloudWatch (4 metrics, 1 alarm), email | about $3 a month |
| Bringing the run back to the Mac (5-10 GB out) | about $0.50-0.90, once |
| **$300 of credits** | **about 13-18 days of continuous training** (5 days if it fell back to on demand, which the scripts never do) |

**Cost per 1,000 updates** = spot price x 1,000 / updates per hour, for example at $0.77/h:

| If the instance manages | $ per 1,000 updates | Updates for $300 |
|---|---|---|
| 446/h (the Mac on MPS) | $1.73 | about 174,000 |
| 250/h (the user's floor for a long run) | $3.08 | about 97,000 |
| 180/h (the Mac on CPU only) | $4.28 | about 70,000 |
| 100/h | $7.70 | about 39,000 |

For scale: phase 2 has done 7,514 updates so far.

## 4. Checking from a phone, with the Mac closed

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
   role"), `brew install awscli`, then sign in as the IAM user. Confirm that the credits cover EC2 spot in
   us-east-1 and note when they expire. Get the spot vCPU quota raised to at least 64.
2. `tools/cloud/aws_setup.sh init`: free resources only.
3. `tools/cloud/aws_setup.sh upload`: 5.2 GB. The Mac must stay awake: about 7 min at 100 Mbit/s,
   35 min at 20.
4. **OK needed:** `aws_setup.sh bench --i-accept-costs`, then read the emailed results.
5. **OK needed,** with decisions 1-2: `aws_setup.sh train --i-accept-costs`. From then on the cloud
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
