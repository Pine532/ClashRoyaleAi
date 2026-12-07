# TODO — the single list of genuinely pending work

Consolidated 2026-08-19 from `CLAUDE.md`, three session handoffs,
`PLACEMENT_COLLAPSE.md`, two executed plans, `perception/README.md`,
`perception/UPSTREAM_REQUESTS.md` and `perception/BOT_REQUESTS.md`.

**Everything here was verified against the source tree, not copied from a
document's own status field.** Items whose work turned out to be already merged
were deleted rather than carried forward — three of them had been sitting in
`UPSTREAM_REQUESTS.md` marked OPEN while the exact code they proposed was in the
tree.

Rules that apply to every item below:

- `include/`, `src/` and `python_ai/` are READ-ONLY unless explicitly asked.
  C++ changes need the exact diagnosis and the exact edit confirmed **first**,
  and go to `perception/UPSTREAM_REQUESTS.md` as a proposal. **That file is
  deliberately EMPTY as of 2026-08-24** — the backlog was worked to zero and its
  33 items are archived in `DECISIONS.md` under "ARCHIVE", headings intact so a
  citation by number still resolves. An empty file means no open proposals, not
  a lost one; start numbering new items at 26 so archived references stay
  unambiguous.
- **Confirm a diagnosis before implementing it, even when the item states one.**
  UPSTREAM item 20 asserted "spawned entities carry no cardId"; they carry
  distinct negative ids and the right name, and the fix it proposed would not
  have named them. The item had been read three times without that being caught.
- Any gameplay-affecting change invalidates the win-rate history. Say so.
- Python is 3.11 only: `python_ai/venv/Scripts/python.exe`.

---

## L. Live sync follow-ups (added 2026-11-18)

The live sync (branch `update/live-sync`, ledger in `docs/LIVE_SYNC.md`, summary in
`CHANGELOG.md`) left this work. It is gameplay-affecting and changed the observation
size, so the first two items gate any training.

1. **Retrain from scratch, or migrate checkpoints.** IN PROGRESS: a from-scratch run
   started 2026-11-18 on macOS (CPU, 2.6 Hog Cycle, `tools/mac_training.sh`, checkpoint
   `runs/checkpoints/livesync.pth`), paused at episode 3,387. The floor check failed (rung-0
   plateau at 0.06-0.09). **Diagnosed** (`docs/live_sync/rung0_stall_diagnosis.md`): the
   documented cold start against the 16-deck pool, not the live sync, since `main` stalls
   identically. In the mirror (`CLASH_PHASE1_DECK_POOL=0`) the same net climbed 0.05 -> 0.48 in
   78 updates. Plan: run long in mirror mode, then switch the pool on with a resume.
   `tools/mac_training_pool_switch.sh` does the switch at rung 4, while the run is still in
   the mirror phase, which ends at rung 8.
   Observation is now 14403 floats (was 13977);
   `python_ai/tools/migrate_checkpoint_card_ids.py` migrates an old-layout checkpoint.
2. ~~**Re-run the side null**~~ DONE 2026-11-18 on a random-init net: 0.482 over 300
   episodes, z = -0.64, PASS. Repeat on the first trained checkpoint.
3. **Unresolved values.** One table, grouped by card: `docs/live_sync/values_to_look_up.md`
   (engine units and level, best value known with its source, why it is open).
4. **Unfinished entries (`CardDefinition::abilityPending`; random decks never deal them).**
   Body-only Heroes: Hero Balloon, Hero Dark Prince, Hero Bowler, Hero Tombstone, Hero
   Electro Wizard. Partly built (flagged 2026-11-18): Elite Barbarians Evolution 182 (Rage
   path), Electro Giant Evolution 186 (de-level pulse). Hero Ice Wizard 184 was built
   with its Snowman on 2026-11-20 (RoyaleAPI developer-build write-up, per the user) and
   is no longer flagged; its Snowman lifetime (5 s), Crown Tower damage (20) and King
   Tower targeting are INFERENCES. The 2026-10-27 refund (official, amount a reading: 2
   elixir) and the Evo Cannon barrage knockback (1 tile, single source) were applied
   2026-11-20 (`bd59bf0`, `be08a38`). Finish each of the rest, then clear its flag.
5. **Tower Troops** (14 items) are deferred to a separate change by decision.
   `include/core/TowerTroops.h` is untouched: its troops are level 11 while the default
   towers are level 9, and its "Tower Princess" option is mislabelled.
6. **Changes that need a new engine mechanic**: `LIVE_SYNC.md` section 3. Also the
   Minion Horde Evolution hit-speed slowdown, the Elite Barbarians Rage path, the
   Electro Giant de-level pulse (no numbers). (The Ice Wizard Snowman was built 2026-11-20.)
7. ~~**Bug: buildings never run deploy effects**~~ FIXED 2026-11-18 (`abccf30`, with the
   user's go-ahead): Goblin Drill, Cannon Evolution, Tesla Evolution. Burst Crown Tower
   damage `b069d65` (Drill 20); the skipped values `58785df`. Gameplay-affecting
   (`CHANGELOG.md`). Upstream report drafted, not posted: `docs/upstream_drafts/`.
8. ~~**Teacher combo test fails.**~~ FIXED 2026-11-18 (`05967fb`): the re-plan (Skeletons
   on the Golem's bridge cell, Hog 3 s later) was judged sensible; the test now stages
   8 elixir, where the planned Hog is still the next action. No teacher code changed.
9. **Smaller engine/model notes.** The Cannon Cart grounds itself with a stun
   (item 32 note); `net.py`'s `aux_card_head` / `cycle_id_head` ignore `num_card_ids`
   (always the live engine width); `test_placement_hires.py::test_both_heads_can_resolve_a_single_column_at_small_scale`
   is flaky; `test_rl_ppo_compaction.py::test_the_LOSS_and_every_diagnostic_are_bit_identical`
   now differs by 6e-8 in `coverage_entropy` (Apple Silicon float32, same family as the
   2 baseline failures).
10. **Perception for the new cards.** `card_map` rows exist (6820f16) and need review
    flags confirmed against the recorded build; detector labels, hand templates and
    the deck pools (`meta_decks.json`) do not cover the 13 new entries yet.
11. ~~**Decision: MPS for training.**~~ DONE again 2026-11-19 23:01: the live run trains on
    MPS with the rollout's draws on the CPU (end of this item). Measured 2026-11-18 on Apple Silicon (torch 2.13):
    a live-size PPO update takes 9.18 s on CPU and 4.06 s on MPS, about 55% of a 16.7 s
    cycle, so roughly 1.4x end to end; rollout inference is no faster (1.38 vs 1.30 ms).
    MPS is not numerically equal to CPU (critic loss 0.00085 vs 0.00102 on one batch).
    Needs `python_ai/rl/base_trainer.py:106` to pick MPS, plus a check that
    `Loss/Ratio_Dev_First_Minibatch` stays ~0 and the side null holds.
    **Checked 2026-11-19: MPS gives wrong results; training stays on CPU.**
    - Same batch, same weights, one full-batch update at lr 0 (the live checkpoint at
      episode 92,392). CPU critic loss 0.220 vs MPS 4.58; MPS log-probs against the
      CPU-sampled ones give max |ratio - 1| = 56; gradient cosine 0.46.
    - Controls: CPU vs CPU agrees exactly, and 1% weight noise fails the gradient criteria.
    - Cause: torch 2.13's MPS `Conv2d` mis-computes a non-contiguous input. `net.py:577`
      passes a strided view (`obs[:, :spatial_size].view(...)`, whose rows skip the scalar
      tail). A synthetic conv on such a view is off by 1.13; with `.contiguous()` it agrees
      to 5e-6. The scalar branch agrees to 2e-6.
    - Option, needs a yes (policy code): `.contiguous()` at `net.py:577`, then rerun the
      check for any other strided op. On that batch the MPS update took 0.7 s vs 4.4 s on CPU.
    **2026-11-19, later: the fix is in (`fd325ed`, user-approved); MPS still blocked.**
    - CPU is bit-identical before and after on one batch: 149 outputs (features, every loss
      and gradient at lr 0, the weights after a full live-config update). A 1-ulp change
      fails the comparison, so the comparison can see one.
    - The update check now passes: losses within 2.4e-7, gradient cosine 1.0000000, and MPS
      log-probs against the CPU-sampled ones give max |ratio - 1| = 4.8e-5.
    - `CLASH_DEVICE` (auto/cpu/cuda/mps) exists now (`1f6de35`). The trainer still crashes on
      MPS, on device mixing outside the network. A scratch copy needed four one-line fixes:
      - `advisors/advisor_target.py:195`: `.numpy()` on a device tensor.
      - `advisors/advisor_target.py:231`: slot weights built on CPU.
      - `rl/base_trainer.py:481`: `torch.full` on CPU, concatenated with device hand ids.
      - `rl/base_trainer.py:487-488`: advisor targets stored on CPU.
    - With those four, a scratch MPS run trained cleanly: `Ratio_Dev_First_Minibatch`
      1.5e-5 to 3.1e-5, no non-finite skips, losses in line with the CPU run. They need a
      yes (trainer and advisor code). Then the 10-minute timing at a pause: CPU measured
      182 updates/h (19-21 s each, rung 3).
    - `net.py:615` (`hires_features`) still feeds the trunk a strided view and is wrong on
      MPS (off by 1.79). Training never reaches it (the rollout and the update pass the map
      from `extract_features_hires`); `search/search.py:119` does.
    **Resolved 2026-11-19 (user-approved):** the four device fixes (`82a5c1b`) and
    `hires_features` (`de95494`), each with tests.
    - CPU stays bit-identical. Function level: 2,514 outputs over all 500 steps of a real
      rollout match, including the RNG state after each coverage draw. Update level: 149
      outputs match. A 1-ulp control fires. A full rollout cannot be compared: seeded
      rollouts differ run to run (unseeded teacher draw).
    - Timing, same checkpoint, rung 3, full pool, 10 minutes each with the machine to
      itself: CPU 184.3 updates/h, MPS 394.6 (2.14x, against the 1.10x the user required).
      The first 6 MPS updates: ratio self-check max 4.6e-5, no non-finite skip, losses
      inside the CPU window's range.
    - Live run switched at episode 102,047. `tools/mac_training.sh` now defaults to MPS
      where available.
    **Reopened 2026-11-19 21:19: MPS produces non-finite gradients; the live run is back on CPU.**
    - `Loss/NonFinite_Skips` ("must stay 0") was 0 in all 2,778 CPU updates of this run. On
      MPS it fired in 1 of 119 updates (17:24-17:42; missed at the time) and 3 of the first
      11 after the 21:17 resume. Every time it is exactly 4: minibatches are reshuffled each
      epoch, so one segment of the batch goes non-finite on MPS in every one of the 4 epochs.
      The guard drops those minibatches before the step, so the weights stayed intact.
    - The live run went back to CPU at episode 106,705 (copy
      `runs/checkpoints/livesync.pth.pause_20261119-2119_mps_skips_ep106705`).
      `d01c05c` reverts the MPS default; `CLASH_DEVICE=mps` still opts in.
    - The ratio self-check (3e-5 to 5e-5) and the loss levels were in line throughout, so
      neither can see this fault.
    - Next: capture a batch that skips on MPS, replay the failing segment on CPU and MPS
      with anomaly detection, and find the first op that goes non-finite.
    **Diagnosed 2026-11-19 22:10: MPS's sampler draws zero-probability actions.**
    - A scratch MPS run from the episode-106,705 copy skipped on its 22nd update; the
      update dropped one minibatch in each epoch, the same pattern as the live run.
    - The update is not at fault. One stored row (step 458, env 5) has old logprob `-inf`.
      Replaying the update on CPU fails identically, on the same single segment.
    - That row is a wait step (the no-card action, the only legal card). Its placement is
      cell 370, but only cells 0-287 were legal, and on both devices cell 370 recomputes to
      probability exactly 0. The ratio becomes `-inf - (-inf)` = NaN, and the NaN spreads
      to the whole minibatch.
    - `Categorical(logits).sample()` on that row's own distribution, 20,000,000 draws each:
      CPU 0 zero-probability samples, MPS 186 (9.3e-6). A planted illegal cell is detected,
      so the counter can see one. At 4,000 rows per update that is about one bad batch
      every 27 updates, matching the live rate (about 1 in 30).
    - Sampling sites in the rollout: `rl/base_trainer.py:334` (card), `:339` (placement),
      `rl/abilities.py:77` (abilities). Option, needs a yes (trainer code): sample from the
      logits on CPU. On CPU that is a no-op, so CPU stays bit-identical.
      Scripts: scratchpad `mpscheck/capture.py`, `replay.py`, `which_head.py`, `sampler.py`.
    **Fixed 2026-11-19 (user-approved): the draws run on the CPU; the live run is on MPS again.**
    - `dde8e1a`: `rl/sampling.sample_categorical` serves the card, placement and ability
      draws. On MPS, 2,000,000 draws hit no zero-probability cell; torch's own MPS draw hit
      17 (the control), and a mutant helper that draws on the device fails the test.
    - `5edf61d`: the rollout prints and counts any sampled action with a non-finite log-prob
      (`Rollout/NonFinite_Sampled_LogProb`, must stay 0). `7174f68`: `mac_training.sh status`
      and the new hourly `row` show both counters and warn on nonzero.
    - CPU bit-identity, whole rollout and update: in-process envs with every generator
      seeded (the teacher's `default_rng(None)` from a counter), 2 rollouts and 2 updates,
      205 outputs (actions, log-probs, hidden states, coverage, weights, stats, RNG states).
      Old vs new identical; old code twice identical; a 1-ulp weight nudge changes 141.
    - 10-minute timing, machine to itself, from episode 116,042: 376.4 updates/h vs CPU
      184.3 (2.04x), 0 skip updates and 0 bad samples over 63 updates, ratio self-check max
      9.2e-5, critic/entropy/clip-fraction means inside the CPU log's last-60 range. At the
      old fault rate 0 skips in 63 updates had about a 12% chance, so the sampler test is
      the strong evidence and the window the end-to-end confirmation.
    - Live run on MPS from episode 116,042 (23:01). A plain `start` uses CPU since
      `d01c05c`; `CLASH_DEVICE=mps` selects MPS.
    - The coverage slot draw (`rl/coverage.py`, `torch.multinomial`) moved to the CPU too
      (`cdb8eb2`, user-approved; MPS picked zero weights 17 in 2M over 612, 1 in 20M over 4).
      `mac_training.sh` defaults to MPS again (`7a6a992`). Live restarted on that code at
      episode 123,242 (23:35, rung 4).
    - Left on the device, outside the approval: the periodic demo replay
      (`rl/replay.py:52,55`). It never feeds training; a bad draw would only put an illegal
      move in a saved replay. Found in review.
12. ~~**Decision before phase 2: partly implemented cards reach opponents.**~~ DONE
    2026-11-18 (user's decision): 182, 184 and 186 are flagged `abilityPending`, so
    `sample_random_deck` never deals them. (Update 2026-11-20: 184's Snowman was built and
    its flag removed, so random decks can now deal it; 182 and 186 stay flagged.) Original note: Phase 2's
    scripted bots take `clash_royale_env.sample_random_deck()` (`envs/selfplay_env.py:147`).
    It skips the 5 ability-pending Heroes but can deal ids 180-184 and 186-188, including
    the partly implemented Evo Elite Barbarians (182), Hero Ice Wizard (184) and Evo
    Electro Giant (186) (about 1.4-3.3% of decks each). Phase 1's pool contains none.
    Options: accept, filter in `selfplay_env.py`, or mark them `abilityPending`.
13. ~~**A terminal Ctrl-C can lose the exit save.**~~ FIXED 2026-11-18 (user-approved).
    Cause, reproduced: the Ctrl-C kills the AsyncVectorEnv workers too, and the save's
    `envs.call` (`_merged_deck_pool`, phase 2 `_merged_pfsp`) got the dead worker's
    KeyboardInterrupt re-raised by gymnasium, past `except Exception`. Lost in 2 of 4
    real-process trials before the fix; saved in all trials after.
14. ~~**`profile_training.py --mode torch` crashes**~~ FIXED 2026-11-18 (`4d95722`).
16. ~~**The card mask allowed hand slots the engine had locked**~~ FIXED 2026-11-18 (`393c497`).
    Found by the rung-0 diagnosis. The 20-tick post-cycle lock was not in the observation, so
    10-16% of card attempts were refused (on `main` too). The mask now follows
    `get_hand_cooldown_ticks`, stored for the update. Upstream draft:
    `docs/upstream_drafts/bug_hand_slot_lock_mask.md`.
17. ~~**A restart could leave no copy of the state before it.**~~ FIXED 2026-11-19
    (`6b2a487`, `d38b257`). The deck-pool switch's later saves overwrote the only rung-4
    mirror checkpoint. Saves now keep the last `CLASH_KEEP_CHECKPOINTS` (default 5) full
    checkpoints in `<weights>_history/`, and the pool switch copies the checkpoint first.
15. **`profile_training.py`'s no-engine stub is broken** (pre-existing, since 2026-08-27
    `3d698d0`; found in review). `_engine_constants_from_header` cannot parse
    `NUM_CARD_IDS = CARD_ID_COUNT`. The stub's `observation_size()` and boundary mode's
    no-engine fallback also omit the two opponent-cycle blocks (13891 instead of 14403),
    and the boundary default `n = 13606` is stale. Only affects a box with no built engine.
18. **Decision: wait steps' placement in the PPO ratio** (found 2026-11-19 tracing L11;
    measured, NOT changed, because it changes what the policy learns). On a decision row
    where the no-op arm is drawn, the rollout still samples a cell, which the engine ignores.
    That cell's log-prob enters the ratio and the actor gradient (`rl/ppo.py`:
    `new_logprobs` = card + placement on every row). Only the placement entropy excludes it
    (the `placed` mask, DECISIONS 2026-08-11). Captured live batch, episode 107,454, rung 3,
    one live-config update on CPU (scratchpad `mpscheck/waitstep.py`):
    - 1,290 of 2,141 decision rows (60%) are waits.
    - On wait rows the placement part of the log-ratio averages 0.246 against 0.034 for
      the card part, so the ratio mostly measures a cell that never reaches the board.
    - It decides clipping. With the placement part, 69.7% of wait rows pass gradient;
      card part alone, 96.3%. It flips 28% of wait rows.
    - The placement head's actor gradient from wait rows (adv x log pi(cell), inputs
      detached) is 1.53x the norm of that from real placements, with cosine -0.001: noise
      in the parameters every card's placement uses.
    - Related, safe either way: non-decision rows are excluded by multiplying with
      `mb_decision`. A row whose stored log-prob is -inf (the L11 sampler fault) gives
      inf x 0 = NaN. `torch.where` would exclude it without changing any finite result.
    - Options: leave it; drop the placement term from the ratio on no-op rows (changes
      learning, and voids the comparability of the win-rate history); `torch.where` only.
    **2026-11-19, the user's decision:** (b) now, (c) tested first.
    - (b) is in (`cfe2182`). The log-ratio is masked with `torch.where` before exp; a mask on
      the surrogate alone would still send 0 x inf back through exp. CPU stays bit-identical.
      The live run has it since 23:35.
    - (c) is a switch, default unchanged (`048e48f`): `CLASH_NOOP_PLACEMENT_IN_RATIO=0` leaves
      a no-op row's placement out of the stored and the recomputed log-prob alike.
    - **The test, fixed before running. Start 2026-11-20, after the 16:40 rung report.**
      - Pause the live run and copy its checkpoint. From that copy, two arms side by side
        for 60 minutes each, on MPS with the HEAD code: (b) with the switch unset, (b)+(c)
        with it at 0.
      - Seeding as in the bit-identity check: in-process envs, `cfg.seed` 1234, and the
        teacher's `default_rng(None)` from a counter. Harness: scratchpad `mpscheck/armrun.py`.
      - Compare at matched updates U = min of the two arms' update counts.
        - Win rate over all episodes of updates 1..U, with W100 every 10 updates.
        - Placement-head gradient coherence: the norm of the summed minibatch gradients
          over the sum of their norms, averaged over updates 1..U. Expected higher under (c).
      - Rung first. If the arms end on different rungs, the higher rung wins. If only one
        arm was demoted, it loses.
      - On the same rung, (c) is "at least as good" if its win rate is at least (b)'s minus
        1.96 standard errors of the difference (two proportions, unpooled).
      - If so, adopt (c): make the switch's default off, with a test. Restart the live run
        from its own pre-arms checkpoint. Mark that point in DECISIONS and in
        `runs/HOURLY_STATUS.md` as where earlier win rates stop being comparable.
    - **Result, 2026-11-20 13:51-14:51 (run early: the user moved the deck switch up).**
      Both arms started from the final Hog checkpoint (episode 300,433, rung 5) at HEAD
      `b106eaa`. Matched at U = 221 updates; 0 skips and 0 bad samples in either arm.
      - (b): rungs 5→6→5→6→5 (updates 36, 84, 156, 213), 902/4857 = 0.186 overall;
        rung 5 602/2528 = 0.238, rung 6 300/2329.
      - (b)+(c): rungs 5→4→5 (updates 16, 186), 1390/4997 = 0.278 overall;
        rung 4 1210/3835, rung 5 180/1162 = 0.155.
      - Placement-gradient coherence 0.125 (b) vs 0.151 (c), as expected by construction.
      - The rule as written says adopt: same end rung, both demoted, and 0.278 clears
        0.186 − 1.96 × 0.008 = 0.169. But the overall win rate mixes rungs: (b) spent
        half its games on rung 6, (c) most of its games on rung 4. On the one shared rung,
        rung 5, (c) fails the same test (0.155 against a bar of 0.212), and (b) reached
        rung 6 twice while (c) dropped below its start rung for 170 of 221 updates.
      - **The user's decision: keep (b) only.** (c) is not adopted; the switch stays at
        its default (on). Lesson for any rerun: compare win rates within a rung, never an
        overall rate across arms that played different rungs. (Scratchpad
        `mpscheck/l18/judge_l18.py`, `verdict.json`.)
      - **Rerun (the user, 2026-11-20):** later, on the Minion Giant deck, only if there is
        spare machine time, and not during the weekend run. Judge the arms on the fixed
        200-game benchmark (`runs/tools_scratch/bench.py`: frozen copies of each arm's
        checkpoint, the same 17 opponents), not on curriculum win rates. This applies to
        every future A/B test.
19. **Lightning's placement rule and the per-card floor (2026-11-21).** Option A is done:
    the advisor target scores a top-HP spell by the engine's rule (`tactics.spell_top_targets_map`;
    docs/DECISIONS.md 2026-11-21). Option B, `CLASH_DECK_COVERAGE_COEF=0.05`, runs as an A/B
    from the post-A checkpoint. The rule was written before it ran: adopt only if B's wins on
    `bench.py --rung 10` (200 games) >= the control's.
    - **Result (2026-11-21 19:24): B not adopted.** Rung 10: control 144/200, B 132/200. Rung 3:
      181 vs 176. The floor raised Lightning plays from 0.07 to 0.17 per game and Evo Cannon plays
      from 0.64 to 1.55, without the wins. The live run continues without the floor (DECISIONS
      2026-11-21).
    - Open: option A's effect is not yet visible after 600 updates (rung 10 144/200, the same as
      before; Lightning 0.07 plays per game). Read the watchdog's 6-hourly rung-10 rows
      (`runs/PROGRESS_MINIGIANT_R10.md`) before deciding anything more about Lightning.
    - 2026-11-22: still not visible. Lightning played 0.03-0.21 per game over the weekend's copies,
      the same range as before option A. The mirror run ended with phase 2's launch (item 21).
20. **The plateau window, scaled to throughput: after the weekend** (the user approved it in
    principle on 2026-11-21; not before the watchdog ends, 2026-11-23 12:00). The 1,500-episode
    patience dates from 2026-09-03, at about 12 episodes per update (123 updates, 1.6 h). At
    35 episodes per update it is 43 updates, about 5 min. As proposed:
    - Count patience in PPO updates, about 120 (about 4,200 episodes now).
    - Backstop about 320 updates; stall 120 and floor alarm 80, also in updates.
    - `PLATEAU_WINDOW` 500 → 2,000: a 500-game window's noise (about ±0.043) is twice the 0.02
      improvement step.
    - The constants live in `python_ai/rl/curriculum.py`. Each change gets a test that fails
      before and passes after.
    - Note (2026-11-22): it does not cover rung 10, the top rung, which has no gate and no
      plateau exit. Leaving rung 10 is the phase-2 entry rule (`CLASH_PHASE2_ENTRY_WIN_RATE`).
21. **Phase 2 from the Saturday 19:15 copy (started 2026-11-22 19:23; DECISIONS 2026-11-22
    evening).** The mirror run's rung-10 benchmark fell 144 → 118 over Sunday. Phase 2 was
    started from the 144/200 copy (episode 472,735), through train.py's own path: entry rate 0,
    the random-opponent phase, then the handoff to train_selfplay.py.
    - Watch: the 6-hourly rung-3 and rung-10 benchmarks (`runs/PROGRESS_MINIGIANT_P2*.md`). The
      best rung-10 copy is kept at `runs/checkpoints/minigiant_p2_best_r10.pth`. Two scores in a
      row below 130/200 are reported, and the run is not stopped (the user).
    - Watch: the head-to-head against the starting copy, the main measure of self-play
      (`runs/PROGRESS_MINIGIANT_P2_H2H.md`, 200 games every 6 h; DECISIONS 2026-11-22 night).
    - Decide at the 2026-11-23 23:41 benchmark, the first after 24 h of phase 2:
      - head-to-head ≥ 0.55 and rung 10 ≥ 130/200: keep going;
      - head-to-head ≥ 0.55 and rung 10 below 130: propose about 20% rung-10 teacher games with the
        meta pool;
      - head-to-head below 0.55: report with the training stats and change nothing.
      The watchdog notes the branch at the top of `runs/HOURLY_STATUS.md` and changes nothing.
    - Open: the decline's cause. It is not established from the logs. Candidates: the phase-1
      opponent mix, and the placement-entropy step in the cheap defensive cards. Read phase 2's
      placement entropy (deliberately high at its start) against its rung-10 rows.
    - Open: `mac_training.sh status` and `row` read only phase 1's log. In phase 2, read
      `runs/training_selfplay_pfsp.log`; the phase-2 watchdog does.
22. **Log the KL between the old and new policy, at the next restart, not before (the user,
    2026-11-22 night; DECISIONS 2026-11-22 night).** The rung-10 decline could not be read for
    policy drift: an update logs the clip fraction and the advisor KL, but no KL between the
    rollout policy and the updated one.
    - Where: `python_ai/rl/ppo.py`. The update already holds each row's log-ratio (`log_ratios`,
      about line 316, with rows outside `decision` set to 0) and takes the clip fraction from it
      (about line 495).
    - What: per minibatch, the mean over decision rows of the approximate KL
      (ratio - 1) - log(ratio), which is non-negative and exact to second order. Log its mean
      over the update, and the value after the last epoch, since the drift accumulates over the
      epochs.
    - Then: add a field to `UpdateStats`, write it to TensorBoard next to `Loss/Clip_Fraction`
      (`rl/base_trainer.py`, about line 651) and to the `>> Update` line (about line 722).
    - Test (fails before, passes after): a minibatch with known ratios gives the known KL; rows
      outside `decision` do not count; ratios of exactly 1 give 0.
    - When: `python_ai/` is live under the phase-2 run, so the edit waits for its next restart.
      Logging only: no effect on the loss or the checkpoint.
23. **The opponent tracker: build now, A/B after Monday's decision (the user, 2026-11-22
    late; DECISIONS 2026-11-22 late; design in `docs/ROADMAP_TOP_PLAYERS.md` section 5).**
    - Inputs: the opponent's seen cards, hand and next card from the cycle, and an elixir
      estimate. Plus the bot's own next card, and Hero-ability elixir spent by either side.
    - Where: a separate worktree and branch. The main checkout stays on the live run's code.
    - Tests and a migration script that keeps the optimizer state.
    - A/B: 2,000 updates per arm; 400 head-to-head games. Adopt at 0.55 or better with
      rung 10 no more than 10/200 below the control; 0.50-0.55 extends once; below 0.50
      rejects. Arms link the shared pool read-only and write their own snapshots under
      `runs/ab_*/`.
    - Not before the 24-hour decision is applied. It now comes after 24 h of phase-2 training, not at a
      wall-clock time (paused 2026-11-23 12:29 with 16 h 50 min trained; DECISIONS 2026-11-23).
    - Settled (the user, 2026-11-23): a second inconclusive result is not adopted, and the live run
      pauses while the two arms train.
24. **Parked (the user, 2026-11-22 late).**
    - Exploiters: they need Hero-ability support in `trainers/exploiter.py` first.
    - Lookahead: it needs item 23's tracker, so search does not read the opponent's true hand.
    - A bigger network: test a bigger board encoder first (1.3% of the parameters today).
25. **Live play: detect an opponent's Hero press from what is on screen (the user, 2026-11-23;
    DECISIONS 2026-11-23).**
    - The simulator's tracker learns of an opponent press from the engine (was the ability ready when
      pressed). It stays that way in training.
    - Live, the perception side must feed `on_ability` from the visible effect instead, for example
      the ability firing on the board. Until it does, live play counts no opponent Hero spend.
26. **Training-iteration speed: measured, fixes proposed, none applied (the user, 2026-12-06).**
    - Measured with `runs/tools_scratch/profile_update.py` on scratch copies (phase 2, 16 x 250).
      On MPS (the Mac's setup), one iteration takes 7.7 s (470 updates/h; the live run logged 446),
      and the main process keeps only 0.4-0.6 of 18 cores busy:
      - rollout, 4.6 s:
        - worker stepping 1.1-1.3 s, during which the main process waits;
        - per-step Python and GPU transfers about 1.8 s (`_draw_coverage` 0.7 s, truncation
          bootstrap 0.3 s, `on_step` 0.3 s, distribution objects 0.4 s, about 16 transfers to the
          GPU and 13 syncs back per step);
        - 250 batch-16 network calls about 1.1 s;
      - update, 3.1 s: backward 1.2 s, clip and step 0.5 s, losses and indexing 0.4 s, forward
        about 0.8 s (the placement head runs twice per minibatch: chosen card and coverage card).
    - On CPU alone, 185 updates/h at 6 threads and 218 at 4. The update is 76-80% of the iteration,
      and 67% of the update is `convolution_backward` (9.9 s per update). This Mac build has no
      oneDNN, and the two dilated convs fall back to `slow_conv_dilated2d`. On the GPU, the same
      backward takes 1.2 s.
    - Measured and not worth a restart: distribution validation off plus fused Adam gave 470 to
      479/h, within noise.
    - Proposed, each needing the user's OK, a test and a restart:
      1. overlap worker stepping with the main process: two groups of 8 envs, alternating;
      2. cut the rollout's per-step overhead: vectorize the coverage draw, build buffer rows on the
         CPU and move them once per rollout;
      3. batch the two placement passes into one call;
      4. for CPU-only machines: per-phase thread counts, or channels-last for oneDNN (measure on
         Linux), or a GPU.
    - Built and measured 2026-12-06 (the user approved fixes 2, 1 and 3 on scratch copies, in the
      worktree `../ClashRoyaleAi-speed`; none applied to the live run before the 24-hour decision).
      Proof of identical output: `python_ai/tools/rollout_equivalence.py` replays one recorded set
      of env outputs through two checkouts and compares fingerprints of every action, buffer row,
      batch, update statistic, weight and optimizer state. Speed: interleaved MPS runs while the
      live run shared the Mac, so the gains are relative.
      - **Fix 2, recommended:** bit-identical on CPU and MPS (branch `speed/rollout-overhead`,
        commits 12985b9 and 6e8b1fb). Per rollout step, copies back from the GPU 9.2 -> 2.0 and
        moves to it 12.0 -> 6.0. Updates/h 414 -> 469 and 397 -> 460 in two A/Bs (about +15%).
      - **Fix 1, not recommended:** built as deferred bookkeeping (each step's shaping, buffer row
        and hooks run while the workers play the next step). It is bit-identical (cb166ef) but
        gives no gain: 460 vs 459 updates/h, because the bookkeeping is only 0.05 s per rollout
        after fix 2. The two-group version would hide the 1.1 s worker wait, but it doubles the
        small network calls and changes the random order: not built.
      - **Fix 3, not recommended:** forward and gradients agree only to float32 roundoff. No gain:
        546/510/474 vs 539/495/469 updates/h. Side branch `speed/fix3-batched-placement`.
      - Fix 4: skipped unless the run ends up on a CPU-only cloud machine (the user).
27. **CLASH_SEED does not make a phase-2 run reproducible on the Mac (found 2026-12-06).**
    - Spawned workers (macOS's default start method, and the cloud venv's) do not inherit the
      parent's seeds, and `selfplay_env` seeds only its own scenario generator and the engine's
      deal. Its frozen opponent samples with the worker's unseeded torch generator
      (`_opponent_action`). Two seeded runs differed at the first observation.
    - Proposed: seed each worker's torch, numpy and stdlib generators from its `scenario_seed`.
      This changes only seeded runs. `rollout_equivalence.py` works around it by replaying
      recorded env outputs.
28. **`test_the_action_space_is_NOT_empty_below_the_bankruptcy_floor` is flaky, 1 in 70 (found 2026-12-07).**
    - It deals an unseeded opening hand of the 2.6 deck, and 1 hand in C(8,4) = 70 holds only the four
      cards costing more than 2 elixir. It failed once in the x86 container's suite and passed 3 of 3
      alone.
    - Proposed: set the hand explicitly (`set_hand_for_team`), or assert on the deck's costs. Until
      then the cloud allows it (tools/cloud/cloud.conf).

---

## P0. Real phone / live app integration — HIGH PRIORITY, not started (added 2026-11-10)

**Goal:** the bot plays Clash Royale running on a PHYSICAL Android phone. It
captures the live screen, feeds the perception and decision loop, and taps
its decisions back, fast enough to play a real-time match.

**Where things stand.** Every live piece exists, but is built and measured
against the BlueStacks EMULATOR on the Windows box. Nothing has run against a
phone, and nothing has run live at all since the teacher policy landed (item 0:
"live dry run pending"). **Do item 0's emulator dry run first.** It separates
"the loop is wrong" from "the phone path is wrong", and both are new.

**What assumes the emulator today** (each needs a phone path, not a patch):

| assumption | where | on a phone |
|---|---|---|
| capture reads a DESKTOP WINDOW (Windows.Graphics.Capture) and crops the 9:16 game rect out of it | `capture/window.py` (`NATIVE_WIDTH/HEIGHT` 720x1280) | the phone's screen must reach the host first; most phones are 20:9, not 9:16 |
| `adb exec-out screencap` was rejected at **1.4-4.9 s/frame** | `capture/window.py` docstring | still too slow; do not revive it |
| adb is BlueStacks' own `HD-Adb.exe` | `live/actuator.py` `ADB` | platform-tools `adb`, USB or Wi-Fi debugging, a device serial |
| taps are raw evdev writes to `/dev/input/event4`, "BlueStacks Virtual Touch", **~50 ms** per write | `live/actuator.py` `RawTouch`, `TOUCH_DEVICE` | writing `/dev/input` needs ROOT on a stock phone; the `input tap` fallback costs **~400 ms per tap**, two taps per placement |
| every tap and UI coordinate is in a 720x1280 display | CRBAB `DISPLAY_WIDTH/HEIGHT`, `actuator.card_centre` / `tile_centre`, `TILE_*` | rescale per device, AND re-measure the layout: a 20:9 screen moves the HUD and hand tray relative to the arena |
| readers are calibrated at 549x976 or 720 wide | tower numeral templates `config/templates/tower_549x976`, `unit_hp.CALIBRATION_WIDTH`, hand pools `config/templates/deck_pool_*`, `config/profile_gpg_1920x1080.json` | new templates and a new profile per device resolution |

**The four parts, with the measurement each must pass:**

1. **Capture the phone's screen.** The cheapest route reuses everything:
   mirror the phone to the desktop with scrcpy (open source, adb-based, no
   root) and point `WindowSource` at the scrcpy window. WGC capture is
   unchanged (~100 ms/frame on the emulator); what changes is the game-rect
   derivation for the phone's aspect. The alternative is decoding scrcpy's
   H.264 stream directly, which drops the desktop window but means writing a
   decoder path. **Pass:** a constant-rate capture (`capture/video.py`'s CFR
   check) at >= `DEFAULT_MIN_FPS` (2.0), and per-frame capture latency
   measured end to end. scrcpy's own figures are not a substitute: put a
   visible on-screen clock on the phone and diff it against the capture
   timestamp.
2. **Feed the loop.** Calibrate the new resolution: a profile through
   `calib/homography.py`, then validate it against the arena's own rendered
   tile seams (`tools/validate_grid.py`, the Stage-0 acceptance: 0.105-0.224
   tiles on the recordings). Re-template the tower numerals and the hand
   (`config/templates/`). **Pass:** the `--frames` smoke procedure from the
   2026-11-09 review on a recorded phone session. The ledger must book nothing
   on a static frame, the tower maxima must be plausible, and the hand must be
   read. Then a live dry run (`mvp_loop.py --policy teacher`, no `--act`).
3. **Tap back.** Three options, in order of preference:
   (a) scrcpy's control channel, which injects touch without root and over the
   same connection the capture uses;
   (b) `adb shell input tap`, no root, ~0.8 s per placement measured on the
   emulator; measure it on the phone;
   (c) raw evdev, only on a rooted phone. Discover the touch node with
   `getevent -p`. `_probe_raw_touch` only checks that the hard-coded
   emulator node `/dev/input/event4` exists, which on a phone is some other
   device or nothing.
   **Pass:** `live/placement_confirm.py`'s cross-tab over a full Training Camp
   match. Every issued placement must land on its intended tile (the confirmer
   sees the unit; the ledger sees the elixir), and nothing may be tapped
   outside the arena (`engine_row_is_tappable`). On the emulator 0 of 28
   placements were refused by the game, which is the bar to match.
4. **Make it fast enough, and prove it.** The budget is the existing one:
   decisions at `DECISION_HZ` = 1.0, a board older than `MAX_STALENESS_MS`
   (2,000 ms) is refused, and the emulator measured 917 ms per serial
   iteration, with the detector at ~70% of it and decide-to-land at ~1.6 s.
   **Pass:** over a full match, decision rate >= 0.95 Hz; board age p95 under
   2,000 ms (`mvp_loop` prints both); the actuator never drops a placement it
   was handed (`actuator: N dropped` in the summary, and since 2026-11-09 a
   drop is refused as `actuator_busy` rather than booked); and decide-to-land
   measured, not assumed. If the budget does not fit, the detector is the
   lever: ONNX runtime threads, a GPU or DirectML provider (`.venv-dml`, see
   `perception/README.md`), or a smaller input. Do not add threads around the
   engine (see `.claude/CLAUDE.md`, "do not add threads").

**Play only where automation is allowed.** Supercell's terms of service forbid
bots in online play, and a ladder account can be banned. Test in Training Camp
(`ensure_in_match` in `perception/tools/match_nav.py` already navigates there) or friendly battles
on an account you can lose. `--act` stays opt-in throughout.

**Also blocked by**: the live sensor's known limits (card identity agrees with
the ledger 33.8%, unit-HP recall 0.34-0.56; "Perception-side open work"), and
item 0's remaining live dry run.

---

## S36. Seed portability: a seed means a different game on every build — C++ fix proposed and verified, needs a yes

UPSTREAM item 36 has the full evidence. This is the working summary and the
exact edit, so it can be applied without re-deriving anything. **C++, so
nothing is changed until the maintainer says yes.** NOT gameplay-affecting:
every draw stays uniform.

### The problem, measured 2026-11-10

`std::mt19937` is pinned by the C++ standard, so the same seed gives the same
raw 32-bit numbers everywhere. **The functions the engine draws through are
not.** `std::uniform_int_distribution`, `std::uniform_real_distribution` and
`std::shuffle` are each standard library's own algorithm.

Compiling one probe (`tools/audit/seed_portability_probe.cpp`) against
libstdc++ (g++ 13) and libc++ (clang 18):

| layer | libstdc++ | libc++ |
|---|---|---|
| raw `mt19937(7)` | 327741615 976413892 3349725721 | same |
| `uniform_int_distribution(0, 99)`, seed 7 | 7 22 77 31 43 97 | **47 68 25 67 83 23** |
| `std::shuffle` of 0..7, seed 7 | 2 7 6 4 1 5 3 0 | **7 5 3 6 0 1 4 2** |
| `sample_random_deck(seed=7)` | 154 10 112 83 11 111 43 62 | **159 31 90 8 41 55 102 88** |
| `getAllCardIds()[:10]` | 174 175 171 ... | same |

**What this means in practice.** `env.seed(s)` is the engine's documented
reproducibility tool, and it deals a DIFFERENT OPENING HAND for the same `s`
on Windows (MSVC), in a Linux session (libstdc++) and in the browser lab
(Emscripten = libc++). A seeded result can be reproduced on the machine that
produced it and nowhere else.

The four sites that draw:

| site | draws through |
|---|---|
| `PlayerState::initializeDeck` (the opening hand; `env.seed` re-deals here) | `std::shuffle` |
| `HeuristicOpponent::reset` (its lane) | `uniform_int_distribution<int>(0, 1)` |
| `sampleRandomDeck` (`ClashEnv.h`) | both distributions, over pools built in `unordered_map` order |
| `getAllCardIds()` (`ClashEnv.h`) | `unordered_map` iteration order |

**Blast radius today is small.** No training path passes a seed: every
`sample_random_deck()` call in `gym_wrapper`, `selfplay_env` and `train.py` is
unseeded, and every env is constructed from `random_device`. What breaks is
CROSS-MACHINE reproduction: paired experiments, a seeded test fixture recorded
on one box, and the mirror and dry-run tools (both call `env.seed`).

### The fix, verified before proposing it

A header built only on raw `mt19937` output. Measured 2026-11-10:
- **identical** draws, shuffles and floats under libstdc++ and libc++;
- 600,000 draws over 6 bins land within 0.5% of 100,000 each, so it is
  uniform.

`tools/audit/portable_random_check.cpp` carries this exact code inline, so it
can be checked on MSVC before `include/` is touched. That is the one build not
yet run.

Proposed `include/core/PortableRandom.h`:

```cpp
// Proposed include/core/PortableRandom.h (UPSTREAM item 36, option 1).
// Built ONLY on raw std::mt19937 output, which the standard pins exactly.
// uniform_int_distribution, uniform_real_distribution and std::shuffle are
// each standard library's own algorithm, so the same seed draws differently
// under MSVC, libstdc++ and libc++ (Emscripten).
#pragma once
#include <cstddef>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

namespace portable {

// Uniform in [0, n), n >= 1. Rejection sampling: draws below 2^32 mod n are
// discarded, so the accepted range is an exact multiple of n and x % n is
// unbiased.
inline std::uint32_t uniformIndex(std::mt19937& rng, std::uint32_t n) {
    const std::uint32_t reject_below = (0u - n) % n;   // == 2^32 mod n
    std::uint32_t x;
    do {
        x = static_cast<std::uint32_t>(rng());
    } while (x < reject_below);
    return x % n;
}

// Uniform in [0, 1): the top 24 bits, exactly representable in a float.
inline float uniform01(std::mt19937& rng) {
    return static_cast<float>(static_cast<std::uint32_t>(rng()) >> 8)
           * (1.0f / 16777216.0f);
}

// Fisher-Yates over uniformIndex.
template <class T>
void shuffle(std::vector<T>& v, std::mt19937& rng) {
    for (std::size_t i = v.size(); i > 1; --i) {
        const std::size_t j = uniformIndex(rng, static_cast<std::uint32_t>(i));
        std::swap(v[i - 1], v[j]);
    }
}

}  // namespace portable
```

The call-site edits:

1. `PlayerState::initializeDeck`:
   `std::shuffle(order.begin(), order.end(), rng)` becomes
   `portable::shuffle(order, rng)`.
2. `HeuristicOpponent::reset`: `lane = laneDist(rng)` becomes
   `lane = static_cast<int>(portable::uniformIndex(rng, 2))`, and the
   distribution goes.
3. `sampleRandomDeck`:
   - Build the three pools, then `std::sort` each.
   - `chance01(rng)` becomes `portable::uniform01(rng)`.
   - `eligible[dist(rng)]` becomes
     `eligible[portable::uniformIndex(rng, eligible.size())]`.
4. `getAllCardIds()`: `std::sort(ids.begin(), ids.end())` before returning.
   This makes "the first N ids" mean the same thing everywhere.
5. **Golden-value test** in `tests/core/` (the glob is `tests/core/*.cpp`, and
   a new file needs the build run twice): pin `sampleRandomDeck` and the dealt
   opening hand for seeds 0, 7 and 4242. CI runs the suite on MSVC, so the pin
   is checked there on every push, and a Linux or WASM build that disagrees
   fails loudly instead of silently renaming seeds.

**Cost, stated plainly:**
- Every recorded seed names a different deck or hand afterwards, once, on
  every build including MSVC.
- Any test or note that pins a seeded outcome must be re-measured after the
  change. `python_ai/tests/test_engine_seeding.py` only checks same-build
  repeatability, so it is unaffected.
- Checkpoints, the observation, the action space and training statistics do
  not change.

**Alternatives** (UPSTREAM item 36): sorting alone (measured insufficient), or
documenting a seed as per-build (cheap, and the trap stays).

---

## 00000. Code review of the live path, 2026-11-09 — fixed, one proposal open

A review of `perception/live/` (pipeline, decision loop, actuator, ledger, hand
tracker, confirmer, mirror, tower HP) and of the engine-facing modules. Most of
it was found by RUNNING `mvp_loop.main()` end to end with `--frames` on a static
frame, which nothing had done since the live loop gained the teacher policy.
Each fix has a regression test with a control that must differ
(`perception/tests/test_live_review_fixes.py`, `test_live_tower_hp.py`).

Fixed:

1. **The elixir ledger booked a phantom 1-elixir play on almost every reading
   with the SHIPPED deck.** The drop floor was `min_cost - tolerance`, which is
   0 when the deck holds a 1-elixir card, and 2.6 Hog Cycle holds two (Skeletons,
   Ice Spirit). The bar is an integer, so it sits still between ticks: each
   flat reading "drops" by the regeneration it hid (0 at the cap), and that
   matched a 1-elixir card within the +/-1 tolerance. Measured: 8 plays booked
   in 10 readings of a bar that never moved. It inflated `my_elixir_spent` (an
   observation scalar) and advanced the hand tracker's FIFO on plays nobody
   made. The existing tests used the (3, 4, 5) default costs, whose floor of 2
   hid it. A drop must now exceed this sample's own regeneration by 0.5
   (`MIN_PLAY_DROP_OVER_REGEN`); real 1-, 2- and 4-elixir plays still count.
2. **A second match inherited the first one's ledger.** Only the hand tracker
   was reset at match start, so `spent` leaked into the new match's
   observation. `ElixirLedger.new_match()` now runs on `MatchState`'s start
   transition, and the tower-HP tracker's reset moved onto the same hook.
3. **A dropped placement was booked as played.** With an earlier placement still
   in flight the actuator drops the new one, but the loop still marked the board
   acted on, opened a confirmation that could only fail, and debited the card's
   cost from the ledger. `AdbActuator.last_queued` says whether it was queued.
   The loop refuses a dropped one as `actuator_busy`.
4. **The actuator's 20 s adb timeout could not fire.** The deadline was checked
   between `readline()` calls, and `readline()` blocks until a line arrives, so
   a silent, wedged shell hung the actuator thread forever. Every later
   placement was dropped and `close()` never returned. A reader thread now
   drains stdout into a queue, and the deadline is a queue timeout. Tested
   against a real child process that never writes.
5. **`Snapshot.published_at` defaulted to 0.0** to mean "sat forever", but
   `perf_counter()` starts near boot, so on a machine up for under ~17 minutes
   an unset value read as just published. This was the long-standing
   `test_an_unset_published_at_reads_as_sitting_forever` failure, a real bug
   rather than a flaky test. It defaults to -inf now.
6. **`--frames` replay gave policies the wall clock.** Replay frames are one
   GAME second apart however long inline detection takes (0.6-2.4 s), so
   `TeacherPolicy` would have read every decision as a stall and
   `ScriptedPolicy`'s cooldown ran on the wrong clock. In replay the policy
   gets the frame's own time.
7. **The decision loop busy-spun** on `worker.latest()` until the first board
   arrived, contending for the GIL with the adapter it was waiting for.
8. **The hand tracker could seed a hand holding one card twice** (an icon
   reader that confuses two cards consistently produces exactly that). The FIFO
   kept the duplicate all match, and `set_hand_for_team` refuses it, so the
   teacher held every decision. A hand must be four distinct deck cards.
9. **The tower-HP tracker confirmed "64" as our right Princess's maximum** (an
   ally numeral misread on every frame; ally numerals were never validated). A
   maximum below 1,000 is rejected: no Princess Tower starts below ~1,400.
   Readings below it are still fine.
10. **The mirror would re-cast a spell** if a detected unit ever mapped to a
    spell id. None does today; the table is generated, so it is enforced.
11. **A 55 ms one-off stall on the first damaged unit**: the mirror built the
    encoder's card table lazily, mid-match. It is warmed at startup now (worst
    decision 17.5 -> 9.3 ms in the dry run).
12. `hand_names[decision.slot]` could IndexError on a short CRBAB card list.

Open: **UPSTREAM item 36, revised 2026-11-10 after measuring libstdc++
against libc++; the full write-up and the verified fix are item S36 above** (`tools/audit/seed_portability_probe.cpp`). **Seeded
randomness is build-specific**, and the cause is the standard library's
algorithms, not only the registry order: `uniform_int_distribution` and
`std::shuffle` differ while raw `mt19937` matches. So `env.seed(s)` deals a
different opening hand per build (libstdc++ vs libc++, the WASM lab's), and so
does `sample_random_deck(seed)`. The first version's "sort the ids" fix is
measured insufficient. The proposal now is portable primitives over raw
`mt19937`, plus golden-value tests CI checks on MSVC. No training path passes
a seed (all are `random_device`), so nothing in a run moves today. Every Python
caller of `get_all_card_ids()` was audited and is order-independent: names are
unique, and `net.py`'s card index is `range()`-based. `net.py`'s `_ALL_IDS` is
dead code (python_ai, left alone).

Also measured and NOT changed:
- The ledger's 1-elixir plays are now hidden when one sample's regeneration
  is large (a 3 s stall in triple elixir puts the floor at ~1.6). An integer
  bar cannot separate those from quantisation, and under-counting is the
  safer direction.
- `mvp_loop.main()` still has no test of its own. The `--frames` smoke run
  above is the procedure, and it needs the vendored ONNX models.

---

## 0000. Reflex Lab (browser demo): build the WASM engine and publish

Built 2026-09-28 on `feat/reflex-lab` (`web/lab/`, `tools/lab/`, spec and
plan in `docs/design/`).

1. ~~**Install Emscripten and build**~~ **DONE 2026-09-29**, in a Linux cloud
   session with emsdk 3.1.74 (the version CI pins), in the session's scratch
   space: `web/lab/engine/build.sh`, then `node tools/lab/parity.mjs --cli
   tools/lab/out/lab_cli` printed **all 9,400 tries identical** (47 matchups x
   200, tower damage and defender survival), and `tools/lab/check_lab_ui.py`
   passed every check with the page on the WASM engine. The build now uses
   `-fwasm-exceptions`: 2,000 rollouts a second in Node against 799 with
   `-fexceptions` (native 3,900). Nothing was installed on the maintainer's
   machine.
2. **Publish**: enable Pages (Source: GitHub Actions) and run
   `.github/workflows/lab-pages.yml` by hand. The README already links
   `https://itzik123.github.io/ClashRoyaleAi/lab/`, which is dead until then.
3. **Visitor counting** (optional): sign up at goatcounter.com and put the
   site's endpoint in `web/lab/index.html`'s `<meta name="goatcounter">`
   (`web/lab/README.md`, "Counting visitors"). Off until then.

Open, not blocking: the learner settles in a local optimum on some seeds
(Royal Giant vs Bomb Tower: 75% of the best on two of three seeds; the
annealed entropy bonus fixed Giant vs Cannon); UPSTREAM item 33 (Tombstone
trap) keeps the Tombstone out of the roster until it is fixed. UPSTREAM
items 34-35 (Battle Ram, charge speed, Bomb Tower) are applied and the
`.pyd` rebuilt with them on 2026-09-28: the paused final run's
`mega_knight_ram` opponent plays the corrected Battle Ram on resume.

---

## 000. ~~Python follow-ups to UPSTREAM item 32~~ DONE 2026-09-27

The engine half of item 32 left 8 `python_ai` tests pinning the old
behaviour. All three fixes are in, on the maintainer's go-ahead; details and
numbers in item 32's "Python suites" note:

1. ~~**The win-condition probe cast a body-spawning spell on the tower
   centre**~~, the Graveyard's worst cell (81 in 30 s, under the 250 floor), so
   `graveyard_control` resolved no win condition. `teacher.spell_attack_offset`
   now measures 25 cells around the tower and keeps the best. The resolver
   probes there, and the teacher casts there too. Graveyard 194 per elixir
   (WEAK, above the floor), Goblin Barrel 440 (was 240). (4 tests.)
2. ~~**`card_probes.roller_damage` cast from `BRIDGE_Y`**~~, where the Barbarian
   Barrel is now refused. It steps back to the furthest castable row: 232.
   (1 test.)
3. ~~**`tactics.FIREBALL_RADIUS = 2.5` restated a radius the engine no longer
   has**~~. It is measured at import (`card_probes.spell_radius`): 2.75. (3 tests.)

**Open, found while fixing it:** the teacher's combo families
(`_combo_supported_push`, `_combo_counter_push`, `_combo_spell_then_push`,
`_combo_push_then_spell`) place the win condition on `tactics.best_hog_cell`,
the bridge, whatever the card is. That suits a walker. For a Graveyard, a
Goblin Barrel or a siege building the cell is wrong. The rollouts score those
candidates against the single-card one at the tower; whether the teacher ever
picks one was not measured.

## 00. Pre-launch audit follow-ups (2026-09-15) — open, none blocks the run

The audit and its fixes are in `.claude/CLAUDE.md` ("2026-09-15: the pre-launch audit");
the operator's steps are `docs/runbooks/FINAL_RUN_RUNBOOK.md`. These were found and left open
on purpose, each with the reason.

1. **Champion / Hero ability training: IMPLEMENTED 2026-09-16, with two gaps.**
   `rl/abilities.py`, sampled and scored in the joint action, phase-2 opponent and
   a heuristic mirror teacher included. What is still missing:
   (a) **readiness is not in the OBSERVATION** -- it rides in `info` and is used
   only as the action mask, so the policy cannot see "my ability is ready" and
   must infer it; putting it in the extra scalars is an engine change and would
   move `observation_size()`.
   (b) **`trainers/exploiter.py` has its own rollout loop and does not sample
   abilities** -- harmless while `EXPLOITER_ENABLED = False`, a silent asymmetry
   if it is ever turned on with a Champion deck. **Made LOUD 2026-09-23:**
   `run_exploiter_burst` now raises NotImplementedError for a deck with ability
   slots, before any file is written. Porting `rl/abilities.py` into its loop is
   still the real fix, needed only if the exploiter is re-enabled.

2. **Does the aux anti-alignment persist after the warm-up?** Measured only over
   the first 12 updates from init (LSTM 1.67x the other terms at cosine -0.84).
   Re-measure with `scratchpad`-style two-pass differencing at ~2k, 10k and 30k
   episodes of the real run. If it persists, the candidates are a smaller
   coefficient or a PCGrad-style projection of the aux gradient on the shared
   modules (costs a second backward per minibatch -- price it first).

3. ~~**The Fireball-keyed shaping terms**~~ **DONE 2026-09-23.** Both spell terms
   follow `card_probes.damage_spell(deck)` -- the deck's finishing spell, ranked
   by MEASURED Crown Tower damage -- published by both envs as `spell_*` keys
   through one builder (`gym_wrapper.deck_spell_info`). The 2.6 deck's reward is
   bit-identical (12 seeded matches, 0 of 2,280 steps differ); a Rocket deck's
   terms go from exactly zero to live. The same pass fixed the probe cutting
   damage-over-time spells off halfway (Poison 368 -> 736) and the teacher aiming
   every spell with Fireball's disc (Rocket +38% value killed). See `CLAUDE.md`,
   "2026-09-23".

4. **The tower PBRS term is not policy-invariant.** It telescopes exactly, but
   Phi(terminal) is never zeroed (-0.465 per episode at init), so it carries an
   implicit terminal tower-HP bonus. Aligned with TimeoutRules' tiebreak and
   probably benign; documented as invariant, which it is not. Decide, then fix
   either the code or the documentation.
   **Documentation fixed 2026-09-23; the CODE decision is still yours.** Measured
   on 16 seeded rung-3 mirror matches: tower residue +0.107 on wins / -0.169 on
   losses; the lethal and solvency potentials leave residues too (2 of 16
   matches, up to +0.125 / -0.019) -- the lethal docstring had claimed "EXACTLY
   ZERO". `weights.py`, `shaping.py` and `CLAUDE.md` now say what is true. The
   code option is one line: `(1 - done)` on the `gamma*Phi(s')` half.

5. ~~**The teacher has no air-defence concept**~~ **DONE for the rung-0
   rules gate, 2026-09-23** (rung 0 is the only rules-only rung).
   `card_probes.damages_air` (behavioural: does the card
   hurt a held Balloon) and `tactics.air_siege_map` (flying BUILDING-targeters --
   the case only anti-air answers; Minions/Baby Dragon are deliberately not in it,
   a ground unit still distracts them). With one on our half, anti-air cards
   outrank everything and ground-only cards play only against a ground threat;
   anti-air cards are aimed at the air threat. 36 seeds paired, lone push, 40 s:
   Balloon 1481 -> 1131 HP lost (9 better / 2 worse / 25 tied), Lava Hound 877 ->
   807 (17 / 7 / 12), pooled sign test p ~ 0.006; Hog control bit-identical.
   **Still open:** rungs >= 2 rank by rollout, and a 2-4 s horizon cannot see a
   Balloon arrive -- rung 2 defends ANY lone push worse than rung 0 (Balloon 1587
   vs 1322, Hog 1294 vs 687 over 12 seeds). A property of short lookahead, not of
   air; noted rather than changed.
   Found on the way (C++, `UPSTREAM_REQUESTS.md` item 30): Goblin Gang's and
   Goblin Hut's Spear Goblins and the Rascal Girls cannot hit air -- their
   helpers lack `.withTargetsAir()`.

6. ~~**Spawner huts measure as tower threats**~~ **DONE 2026-09-23**, and it was
   live: a Splashyard control deck (Graveyard, Poison, Baby Dragon, Bowler, Ice
   Wizard, Tornado, The Log, Tombstone) resolved TOMBSTONE as its win condition,
   and a Barbarian Hut outranked the Giant beside it. `teacher.siege_building`
   (fires at the tower itself, spawns no bodies, not deploy-anywhere) is now the
   one definition both the resolver and `card_probes.building_defends` read.
   Over 28 decks only those two resolutions changed; all 16 pool decks are
   identical. Found on the way: a Goblin Drill was measured and PLAYED from the
   own siege row, where it does 0 tower damage in 300 ticks (2654 beside the
   tower) -- it is deploy-anywhere and is handled as such now. Still open: the
   resolver compares buildings over a 1200-tick window against troops' 300, which
   no measured deck currently turns on.

7. **Engine stat inexactness, not fixed:** last-hit overkill is booked as tower
   damage (a Giant "deals" 3,795 to remove 3,546); `ElixirValueKilledCollector`
   credits zero elixir for a spawned body, so a Fireball clearing a Goblin Gang
   earns no value.

8. ~~**Phase 2's per-opponent PFSP win rates are not checkpointed**~~ **DONE
   2026-09-23**, with the phase-1 deck pool's merge-and-reseed pattern: workers
   now count games per opponent, the trainer stores a COUNT-WEIGHTED pooled
   estimate (a worker's untouched 0.5 is a prior and is not averaged in), and a
   resume seeds every worker with it. `refresh_pfsp_pool` only fills missing
   entries, so the seeded estimates survive it.

9. ~~**`CLASH_*` settings are not stamped in the checkpoint**~~ **DONE
   2026-09-23.** `checkpointing.clash_settings()` goes into every checkpoint;
   `restore_common` prints each differing setting on resume (operational ones --
   paths, cadence, workers, seed -- listed separately). A warning, not an error,
   so the runbook's resume path survives a deliberate change. Legacy checkpoints
   say they predate the stamp.

10. **Two curriculum clocks** (audit 04 C7): the patience constants count scenario
    episodes, the windows they gate do not, so every patience is ~30% shorter
    than the run it was calibrated on. Documented; not changed on a control loop
    already changed several times.

11. **Spells hit Crown Towers for 100% of their damage** (real game: 15-30%;
    Fireball 689 vs 159, Rocket 1485 vs 371, The Log 269 vs 41). Proposed as
    `perception/UPSTREAM_REQUESTS.md` item 29 with the exact edit -- C++, so it
    waits for a yes. A from-scratch run is the cheap moment. The Python side
    already follows whichever the engine does (`card_probes.spell_tower_damage`).

12. **Spawned Spear Goblins / Rascal Girls cannot hit air** --
    `perception/UPSTREAM_REQUESTS.md` item 30, proposed with the exact edit and a
    generic test. Two pool decks field Goblin Gang. (Night Witch was suspected
    too and CLEARED: her bats hit air; the zero was a probe flaw, recorded there.)

13. **Rung 1 is probably WEAKER than rung 0, and rungs 3 and 9 add nothing.**
    Measured 2026-09-23, 2.6 mirror, seat-swapped teacher-vs-teacher matches:

    | rung | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
    |---|---|---|---|---|---|---|---|---|---|---|
    | vs rung 0 (24 each) | 0.38 | 0.58 | 0.79 | 0.79 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
    | vs rung r-1 (32 each) | 0.38 | 0.78 | 0.47 | 0.59 | 0.69 | 0.88 | 0.56 | 0.66 | 0.50 | 0.72 |

    Rung 1 scored 0.375 against rung 0 in BOTH independent measurements (21 of 56
    pooled, ~[0.25, 0.50]) -- suggestive, at the edge of significance. The likely
    mechanism is the one item 5 found: rung 0 is the only RULES-only rung (the
    gate defends reflexively), and rung 1 swaps that for a 1 s rollout that
    cannot see a push arrive (a lone Hog costs rung 2 1294 tower HP vs rung 0's
    687). Not harmful to learning -- an agent past rung 0 clears rung 1 fast --
    but it is a rung of negative difficulty and two rungs of none. Options, NOT
    applied (the curriculum has been changed several times already): keep the
    rules gate for DEFENCE below some horizon and let the rollout rank offence
    only; or drop rungs 1/3/9. Measure a candidate with
    `scratchpad`-style rung-vs-rung matches before and after.

---

## 0c. ~~The overflow test lost its regime to the match-end rules~~ DONE 2026-09-23

**Closed by construction, as proposed below -- and it was worse than a skip.**
Measured on untouched main, 20 runs of the test's own sampler: 11 skip, 6 pass,
**3 FAIL**. Its flag marked an episode contaminated the moment the bar TOUCHED
10.0, which discards nothing unless the bar stays there (failing runs: tainted
MAE 0.007 vs clean 0.0078), and a fit on the tainted subset alone can match a
bar pinned at 10 with a constant anyway. The test now builds two boards with
IDENTICAL observed scalars (tick, both spends) whose opponent differs only in
how long it sat on a full bar: elixir 7.00 vs 0.45, gap 6.55 = 187 ticks at the
cap x 0.035, deterministic. No setters were needed -- real plays, so nothing is
confounded by an external write. (Found on the way: a hand slot is locked for
20 ticks after it cycles, `PlayerState::handCooldownTicks`.)

The original entry, kept for the reasoning:

`test_aux_task_is_not_a_memory_probe.py::test_overflow_is_what_makes_this_task_non_trivial`
**skips** as of 2026-09-06 instead of running.

Its sampler plays ordinary matches and needs some of them to reach the elixir
cap. The match-end rules added the same day end a match at 3:00 whenever the
crowns differ, and TRIPLE elixir begins at exactly 3:00 -- so the opponent now
reaches triple elixir only in OVERTIME, and overflow went from "roughly half of
episodes" (measured 2026-09-02, old rules) to none in the sample.

**The finding is not refuted and the skip must not be read as one.** A cap still
discards elixir no scalar records, so `Aux/OppElixir_MAE` would still be an
overflow detector rather than a memory diagnostic. What is gone is this
sampler's ability to REACH that regime by playing matches.

**The fix is to construct the state rather than fish for it.** `set_elixir_for_team`
and `set_current_tick` (UPSTREAM item 22) can put the opponent at the cap
directly, which tests the actual claim -- reconstruction fails once the cap has
discarded income -- without depending on how long a match happens to run, and
makes the test deterministic into the bargain. Roughly an hour's work.

**Do not "fix" it by lengthening matches or reverting the rules.** The new
behaviour is the real game's, and overflow becoming rare is a genuine and
desirable consequence of it.

---

## 0d. PLATEAU_IMPROVEMENT is calibrated faster than the agent learns

**Observed 2026-09-06, not fixed, and deliberately so.**

The plateau valve refreshes its clock only when the progress signal gains
`PLATEAU_IMPROVEMENT` (0.02) over the best seen at that rung. Measured on the
live run at rung 3, the agent improved steadily and was promoted anyway:

    ep 105,600  0.574   worst 0.07
    ep 107,800  0.624   worst 0.15   <- last refresh of best_rung_episode
    ep 109,200  0.637   worst 0.17   <- +0.013 since, so no refresh
    ep ~109,300 PLATEAU -> rung 4

+0.013 per 1,500 episodes is real learning -- the worst deck more than doubled
across that window -- but it is under the 0.02 the valve wants, so the clock ran
out on an improving agent. The threshold is a RATE and it is set faster than
this agent's actual rate.

**WHY IT IS NOT BEING CHANGED.** Lowering it invites noise to refresh the clock
forever, which is the stall the valve exists to end; raising the patience only
slows it. Both are guesses at a constant, and this file already records three
changes to this control loop in one session, each of which exposed the next
problem. A fourth under the same time pressure is how a control loop gets worse.

**And it is no longer costly, which is the actual argument.** The regression
detector added the same day means a premature promotion self-corrects: if the
new rung makes the agent worse it is demoted on measured evidence rather than on
a constant. The loop is closed even when the threshold is wrong.

**If it is to be fixed, fix the SHAPE, not the number.** Fit a slope over the
rung's progress history and advance when the slope is indistinguishable from
zero, which needs no rate constant at all. Measure it against both real series
already recorded here: the rung-3 plateau (0.641/0.640/0.641/0.640/0.637/0.639)
must advance, and this rung-3 climb (0.574 -> 0.637) must not.

---

## 0e. Search: an opponent model halves the damage and does not rescue it

**Measured 2026-09-06 on ep-111k, `eval/search_vs_greedy_pool_ab.py`.**

### The rollout opponent was the C++ heuristic, not nobody

`SearchCfg`'s docstring claimed "a candidate rollout assumes BOTH SIDES NO-OP"
and that sentence is WRONG -- it cost a whole wrong diagnosis before anyone
looked at the board. `sim.step` runs the C++ HeuristicOpponent, so only OUR side
no-ops. Verified: a 400-tick rollout with our side idle put 2 enemy bodies out
and took 1302 of our tower hp. The docstring is corrected.

So the real mismatch was HEURISTIC vs TEACHER: search optimised against the
opponent every historical result was measured against, while phase 1's opponent
had become the UtilityTeacher.

### Giving the rollout the right opponent helps, and is not enough

`search.rollout(sim, card, x, y, horizon, opponent=None)` takes any object with
`act(env, obs_own)`, which is `UtilityTeacher`'s own interface. Frontier decks,
horizon 4, widening off, n=30, **greedy 0.467 in BOTH arms** -- the control that
makes the pairing trustworthy:

| rollout opponent | search | delta |
|---|---|---|
| C++ HeuristicOpponent | 0.300 | -0.167 [-0.400, +0.067] |
| UtilityTeacher rules-only | 0.400 | **-0.067** [-0.233, +0.100] |

Harmful -> break-even. Search still beats greedy on NO deck: three ties, two
losses. **Expert iteration stays closed** -- there is no expert better than the
student, and CLAUDE.md records that distilling a weak one degrades selectivity.

### The model helps UNIFORMLY, and the horizon problem is separate

Read at n=24 this looked "unchanged at horizon 12" and that was premature. The
completed runs show the model worth about the same at both horizons:

| horizon | heuristic rollout | teacher rollout | gain |
|---|---|---|---|
| 4 | -0.167 | -0.067 | +0.100 |
| 12 | -0.469 | **-0.333** [-0.600, -0.067], p=0.041 | +0.136 |

So the opponent model is worth roughly **+0.12 win rate to search, at any
horizon** -- a real and consistent effect. It does not rescue search because
search starts further behind than that: -0.167 at h4 becomes break-even, -0.469
at h12 stays clearly negative.

**The horizon degradation is therefore a SEPARATE problem and survives the fix.**
Something makes a 12-step rollout worse than a 4-step one by ~0.27 even with the
right opponent, and it is not the opponent.

### The live hypothesis, not yet measured

**Our own side no-ops for the whole rollout.** Every candidate is scored as "I
play this, then stand still while a competent opponent answers", which is mildly
pessimistic over 4 s and grossly so over 12 -- fitting the shape exactly, since
the opponent model helped at h4 and did nothing at h12.

**The obstacle is structural, not a knob.** Scoring is ONE batched network
forward over all candidates' final observations. Making our side act needs a
forward per candidate per step -- 52 at K=13/h=4 against 1 today. Any attempt
should first check whether a CHEAP proxy for our own continuation (the advisor
in `advisors/tactics.py`, which needs no network) closes the gap, because the
full version may simply be unaffordable.

### shipping.py

`USE_SEARCH = False`; the deployable agent runs greedy. The case is now weaker
than when it was set -- search is break-even at h4 rather than harmful -- but
greedy is still >= search and costs ~1.5x less, so there is no reason to enable
it. Pinned by `test_shipping_does_not_use_search_until_it_is_re_validated`.

### The methodology note that cost two wrong conclusions

`PoolTeacherEnv` seeds the ENGINE but `UtilityTeacher` holds its own numpy RNG,
built unseeded by gym_wrapper; below rung 10 its epsilon is non-zero, so the two
arms faced opponents making different random choices and the pairing was only
partial. Caught by the greedy control -- which cannot be affected by search --
reading 0.750 in one run and 0.875 in another on identical seeds. On that bad
harness h4-without-widening read -0.031 and prompted the wrong calls that
"search is neutral at h4" and "widening is the culprit"; seeded, the same cell
reads -0.313.

**A paired harness needs a control that MUST be constant, and it has to be read
every run.** Every result above quotes its greedy control for that reason.

**Measured 2026-09-06 on ep-111k, `eval/search_vs_greedy_pool_ab.py`. This
supersedes the +0.319 that item 2 and `shipping.py` are built on.**

Paired, same seed and pool deck per trial, UtilityTeacher rung 3, widening off,
n=32 each. The greedy control reads **0.844 in all three**, which is the proof
the pairing is real:

| horizon | greedy | search | delta |
|---|---|---|---|
| 4 | 0.844 | 0.531 | **-0.313** [-0.531, -0.125] |
| 8 | 0.844 | 0.312 | **-0.531** [-0.719, -0.313] |
| 12 | 0.844 | 0.375 | **-0.469** [-0.688, -0.250] |

Deviation rate 23-27%, so search really is choosing differently; this is not a
vacuous null. It is negative at every horizon, on the frontier decks as well as
the pool (-0.267), and with widening on or off (-0.433 vs -0.469 at h12, CIs
fully overlapping).

**THE CAUSE IS THE OPPONENT MODEL, NOT A BUG.** A candidate rollout assumes BOTH
SIDES NO-OP. That is a passable model of the C++ HeuristicOpponent, which the
+0.319 and the +0.4025 horizon sweep were both measured against, and a bad model
of the UtilityTeacher, which forward-simulates. CLAUDE.md attached exactly this
caveat to the original result -- "says nothing about neural opponents" -- and
this is that caveat coming due. Nothing regressed; the regime changed.

**TWO HYPOTHESES TESTED AND REFUTED**, recorded so they are not re-run:
* *Widening dilutes the candidate set.* At h12, off vs on is -0.469 vs -0.433.
  It costs something at h4 but is not the driver. (`candidates/dec` 2.5 vs 21.9.)
* *The 2026-09-06 match rules broke terminal scoring.* `terminal_weight` 1.0 vs
  10.0 is -0.531 vs -0.469. Indistinguishable.

### What this means for the plan

**Do not run expert iteration.** There is no expert: distilling a policy from
something no better than itself teaches nothing, and CLAUDE.md records that a
weak expert actively DEGRADES selectivity (3.07 -> 2.31 -> 2.17 as data grew).

**`shipping.py` is affected and this is the urgent half.** It ships horizon 12
search, whose measured cost on its own configuration is **-0.433** [-0.633,
-0.233], p=0.00098. Its sweep (0.563 -> 0.963) was measured against the C++
heuristic and has never been re-run against the teacher. The deployable agent
should run its policy greedy until search is re-validated.

**If search is to be rescued, the lever is the ROLLOUT, not the horizon.** Give
the rollout an opponent model -- the cheapest being the UtilityTeacher's own
rules, which are the same code the opponent uses. `teacher.py`'s docstring
already anticipates this: "If the rollout ever gains an opponent model, this is
the candidate that starts paying."

### A methodology note that cost two wrong conclusions here

The first three runs used an UNSEEDED teacher. `PoolTeacherEnv` seeds the engine
but `UtilityTeacher` holds its own numpy RNG, and below rung 10 its epsilon is
non-zero -- 0.12 at rung 3 -- so the two arms faced opponents making different
random choices and the pairing was only partial. It was caught by the greedy
control, which cannot be affected by search, reading 0.750 in one run and 0.875
in another on identical seeds. On that bad harness h4-without-widening read
-0.031 and looked neutral; seeded, the same cell reads -0.313.

**A paired harness needs a control that MUST be constant, and it needs to be
read every run.** Both wrong conclusions here -- "search is neutral at h4" and
"widening is the culprit" -- came from not having looked at it.

---

## 0b. ✅ FIXED (2026-09-06) — the plateau valve was a timer, not a detector

**Measured, then triggered, then fixed and confirmed, all on the live phase-9
run. Commit `d7ab2e2`.**

`curriculum.py`'s plateau valve advances a rung when the 500-episode win rate
has not improved by `PLATEAU_IMPROVEMENT` (0.02) for
`PLATEAU_PATIENCE_EPISODES` (1500) while staying above `PLATEAU_MIN_WIN_RATE`.
Its own docstring records that **PFSP regulates the readable win rate toward the
hard end of the pool** — and then draws that conclusion only for the level GATE
("a level gate can be structurally unreachable"). The same regulation makes the
plateau's IMPROVEMENT test insensitive, which the docstring does not say.

Measured over ep 83,128 -> 87,540, deck pool on, floor off:

| | ep 83,200 | ep 87,400 |
|---|---|---|
| unweighted per-deck mean | **0.301** | **0.534** |
| worst deck | 0.01 | 0.11 |
| decks below 0.20 | 10 | 2 |
| PFSP-weighted readable win rate | ~0.50 | ~0.50 (flat) |

**The agent improved by 23 points on every one of sixteen decks and the readable
signal did not move, so the valve fired TWICE during the fastest learning of the
run** — rung 2 -> 3 at ep 85,340 and 3 -> 4 at ep 87,540, ~2,200 episodes apart,
which is the establishing window plus the patience. Under PFSP that condition is
satisfied by construction, so the valve is a **timer on a ~2,200-episode period**
rather than a convergence detector. Extrapolated, it walks rung 2 -> 10 in
~18,000 episodes regardless of what the agent learns.

**THE FIX IS THE SIGNAL, NOT THE PATIENCE.** Raising
`PLATEAU_PATIENCE_EPISODES` only slows the timer; it stays blind. The detector
should test improvement on a quantity PFSP does not regulate — the **unweighted
mean of the per-deck estimates**, which moved 0.301 -> 0.534 over exactly the
window the valve called flat. Keep the `PLATEAU_MIN_WIN_RATE` floor on the
readable rate (it is a competitiveness floor and is correct as it stands); change
only what the improvement test reads. Additive, with the current behaviour as the
fallback when no deck estimates exist, so the mirror path is untouched.

**THE TRIGGER FIRED, HARDER THAN ITS OWN THRESHOLD.** It was stated in advance
as "fails to improve by >= 0.02 over the 2,000 episodes after an advance". What
actually happened after the rung 3 -> 4 promotion at ep 87,540 is that the mean
FELL, inside 600 episodes:

| ep | unweighted mean | worst deck | |
|---|---|---|---|
| 87,600 | 0.535 | 0.11 | rung 4 |
| 88,200 | 0.522 | 0.09 | rung 4 |
| 88,600 | 0.515 | 0.08 | demoted to rung 3 here |
| 89,200 | 0.539 | 0.10 | |
| 90,200 | **0.563** | **0.11** | |

The readable win rate collapsed 0.50 -> 0.19 over the same span. **Neither
existing valve would have ended it**: the stall valve needs <= 0.10 and the
backstop needs 4,000 episodes, so the run would have sat there ~4.7 hours.

**THE FIX, AND THE CONFIRMATION.** `CurriculumManager.note_progress` takes an
improvement signal the caller owns; phase 1 passes the unweighted per-deck mean.
The floor test still reads the readable rate — that one is a competitiveness
question and is right as it stands. Demoting to rung 3 reversed the decline
immediately and learning resumed at **+0.030/1,000 episodes**, against rung 3's
own earlier +0.035/1,000 — so the rung, not the policy, was the cause.

**What is NOT established:** whether the ladder can now reach the top rungs at
all. The valve no longer advances on a flat readable rate, so from here a rung
ends only on the 0.65 gate or on the progress signal genuinely flattening. If a
run later sits at one rung for many thousands of episodes with the progress
signal still creeping, that is this change's failure mode and the thing to
watch — it is the 2026-08-28 stall arriving by a third road.

---

## 0a. LAUNCH AND WATCH: the meta-deck pool + the eleven-rung ladder

**Built and tested 2026-09-03, not yet run at length.** Branch
`meta-deck-pool-and-finer-curriculum`. Everything below is the WATCH LIST for
the first real run, because the two changes are gameplay-affecting and every
curriculum gate is now calibrated against a different opponent.

What changed: the phase-1 opponent plays a pool of 16 real meta decks
(`opponents/decks/meta_decks.json`) sampled per episode by PFSP weight instead
of our own deck; the teacher ladder went 6 rungs -> 11 with one knob per rung;
the advance gate went 0.80 -> 0.65; and two new exits (plateau, backstop)
guarantee no rung can hold a run that has stopped improving.

**Watch, in priority order:**

1. **`Decks/WinRate_Min` and the `Decks(win):` console row.** The pool's whole
   risk is a matchup the agent never gets off the floor on. The MINIMUM is the
   number that shows it; the pool average cannot, for the same reason the
   placement head's aggregate entropy could not see a per-card collapse.
2. **P(play | in hand) for Cannon / The Log / Fireball**, via
   `eval/probe_card_usage.py`. **This is the prediction the whole deck-pool
   change rests on and it is NOT yet demonstrated.** The 2026-09-03 sweep shows
   the pool offers 1.5-2.9x the opportunity the mirror did; whether a policy
   retrained on it actually picks those cards up is unmeasured. Baseline to beat
   is the mirror-era 0.0053 / 0.0091 / 0.0011.
3. **How many rungs are cleared by `[PLATEAU]` rather than by the gate.** A run
   that plateaued up every rung is at the top having beaten nothing, which is a
   materially weaker claim than the stage number suggests. Both are printed and
   `Training/Curriculum_PlateauAdvances` logs the count.
4. **Time per rung.** The failure being fixed was 23,040 episodes at one rung;
   the backstop caps it near 4,000 by construction, so anything above that means
   a valve is not firing and the guarantee is broken, not merely slow.

**RESUME, do not restart.** Measured on the 16-deck pool, `model_weights_phase5.pth`
(ep 32,484) averages 0.527 unweighted, clears 0.40 against 11 of 16 decks, and
scores a PFSP-weighted **0.422** -- just above `PLATEAU_MIN_WIN_RATE`, so every
valve is live from episode 1. A FRESH net by contrast won 0 of its first 100
episodes against the pool (see CLAUDE.md, "THE COLD START IS REAL"). Nothing in
the observation or action space moved, so the checkpoint loads unchanged.

**Do NOT compare any win rate across this change**, in either direction. A
mirror win rate and a PFSP-weighted pool win rate are different quantities --
PFSP deliberately regulates the second toward the agent's worst matchups, which
is why `PLATEAU_MIN_WIN_RATE` is 0.40 and is not a "the agent got worse" signal.

**If the deck axis turns out to be too much at once**, the cheap fallback is
`CLASH_PHASE1_DECK_POOL=0` (restores the mirror exactly) or trimming the pool
via `enabled: false` in the JSON -- neither needs a code change or invalidates
a checkpoint.

---

## 0. Stage 2: the live teacher-as-agent loop — BUILT and dry-run 2026-11-09, live run pending

**Both modules exist, are wired as `--policy teacher`, and are tested against
the real engine** (23 cases in `perception/tests/test_live_teacher_policy.py`,
run on a Linux build of the bindings: g++ 13, Python 3.11). Design:
`docs/design/specs/2026-08-24-live-teacher-play-design.md`.

- `perception/live/mirror.py` — `MirrorBuilder.build(gs) -> (env, MirrorGaps)`.
  Body counts on a SEPARATE env first (so `bodies_per_card`'s reset cannot hit
  the mirror), then `seed()` (a deterministic reset: two builds of one frame
  are bit-identical), towers (`fraction * get_tower_max_hp`, `destroy_tower`),
  `set_current_tick`, units (`inject(..., hp=fraction * card max,
  deploy_ticks=0)`), elixir, and the hand LAST, its bool checked and read back.
  The grouping/injection rule is now ONE copy, shared with `forecast.py`
  (`group_units`, `injection_points`, `tile_centre`; forecast's 16 tests
  unchanged).
- `perception/live/teacher_policy.py` — `TeacherPolicy.decide(gs, ready, now)`,
  one persistent `UtilityTeacher(deck, team=0)` at the top rung by default
  (`--teacher-stage`), env rebuilt per decision. Holds (never plays) when the
  hand was refused, the teacher raised, the slot is not ready on screen, or
  the row is not tappable. Measured **~11 ms per decision** (build 0.1 ms,
  teacher 11 ms at rung 10) against the 1000 ms period. `--act` stays opt-in.

**Found while building it, and fixed or pinned:**

- **`mvp_loop.py` could not be imported at all.** `_training_deck_ids` parsed a
  `DEFAULT_DECK` list literal out of `gym_wrapper.py`, which since the
  2026-09-15 audit only re-exports it from `python_ai/deck.py`, so every
  `--policy` mode raised `no DEFAULT_DECK assignment found` at import (and
  `test_deck_hand.py` failed on `main`). It reads `python_ai.deck.DEFAULT_DECK`
  now, a leaf that imports only the engine, so it also follows `CLASH_DECK`.
- **The mirror would have switched the teacher's reactive rollout OFF 8 s into
  every match.** `UtilityTeacher._observe_opponent_spend` counts decisions in
  which `env.get_elixir_spent(1)` did not rise, and a rebuilt mirror's spend is
  always 0, so after `COUNTER_PASSIVE_DECISIONS` it would read any opponent as
  passive. The policy feeds it perception's own signal instead: a new opponent
  card on the board resets the count. Pinned both ways (a quiet board does
  reach the threshold; a new card resets it) plus a test that the teacher
  attribute it writes still exists.
- **`UtilityTeacher` could not be constructed on libstdc++ (Linux).** FIXED
  2026-11-09 on the maintainer's go-ahead: `teacher._probe_env` took
  `get_all_card_ids()[:8]`, which is CardRegistry's `unordered_map` order; MSVC
  happened to yield a legal deck, libstdc++ put Hero Barbarian Barrel (174) in
  slot 0 and the engine refused it, so the teacher module could not even be
  imported. It probes with `SHIPPED_DECK` now. Every probe injects the card
  under test and steps with both sides holding (`step_self_play`, no play), so
  the deck cannot change any result. Verified on a Linux build: 166 teacher
  tests pass (0 could run before), python_ai suite 1,007 pass. The two that
  fail there are environmental (`test_rl_ppo_compaction`'s round-off bound
  under torch 2.15 vs the pinned 2.13; `test_checkpoint_paths` under a
  `CLASH_WEIGHTS` override) and never import the teacher.
- **Plan-clock drift is CORRECTED, not just measured.** `tick_plan` advances
  the teacher's combo plan one second per `act()`, so a stalled decision used
  to stretch a planned escort gap (3 s planned, 5 s played after a 3 s stall).
  When an interval spans more than one period, `TeacherPolicy` calls
  `tick_plan()` once per missed decision before `act()`: the plan follows wall
  time, and a follow-up that came due during the stall is offered and
  re-scored then -- late, never lost. Jitter inside `DRIFT_TOLERANCE_S` (0.5 s)
  is left alone. No change to `teacher.py` was needed.

**What remains:**

1. **A live dry run** against an emulator (`mvp_loop.py --policy teacher`,
   no `--act`), reading the `mirror, last build fabricated:` and `tower HP:`
   lines and the teacher summary. Real detector error, the actuator and the
   game accepting the tap are what only a live run can test (design section 7).
   **The cloud session that built this has no emulator, adb or recordings**, so
   it ran the stand-in below instead.
   `perception/tools/teacher_dry_run.py` drives the same `TeacherPolicy` from a
   replay JSON. Each second becomes the GameState perception would report,
   with the sensor's blind spots modelled: a damaged unit's bar is read with
   probability 0.5, spawned bodies arrive unmapped, and units are optionally
   dropped and decisions stalled. On the frozen `replay_ep1026.json`, rung 10:
   99 decisions, 0 illegal plays, 0 untappable plays, 0 teacher errors,
   `decide()` p50 1.1 ms / p95 4.4 ms / max 17.5 ms. Per build, 0.74 units
   assumed full HP and 0.49 unmappable. With 20% of decisions stalled and 10%
   of units dropped: 16 stalls, plan caught up 21 s, residual drift +0.00 s.
   Pinned as a test.
2. **Still fabricated, by construction**: opponent elixir (assumed 5.0 -- no
   opponent bar exists), opponent hand and deck (unobservable; our deck by
   default), opponent cycle (`note_played_card` not replayed; the teacher does
   not read it), unit HP where no bar was drawn (recall 0.34-0.56). Every one
   is a `MirrorGaps` field. Princess Tower HP is now read from the printed
   numeral (`live/tower_hp.py`, below), so `towers_assumed_full` should mostly
   read empty live -- the dry run is where to confirm it.

Bias throughout: **no-op over a wrong action.**

---

## 1. ✅ DONE (2026-08-20/21) — Utility Teacher evaluates MULTI-CARD COMBO placements, and can now afford them

**Built, tested and measured.** `UtilityTeacher` candidates are now SEQUENCES of
placements rather than single cells, and the teacher plans, commits to and
executes two-card combos. Full write-up with every number is in
`DECISIONS.md`, "2026-08-20 (later): the MULTI-CARD teacher".

The short version:

- `Candidate` carries a tuple of `PlacementStep`s; `.slot/.x/.y` still mean the
  first step, so nothing downstream changed. Six curated families
  (`supported_push`, `counter_push`, `defensive_stack`, `cheap_defence`,
  `spell_then_push`, `push_then_spell`), round-robin under a `max_combos`
  budget that is a new competence axis in `TEACHER_STAGES` (0/0/2/3/4/4).
- **No C++ change was needed.** A 0-tick `step_self_play` places nothing and
  `gym_wrapper` gives the teacher one action per decision, so a combo is a
  sequence across consecutive decisions -- which is the shape the +448.5 tower
  HP "supported push" was measured at anyway. Per-entity deploy time verified
  from Python.
- **The generator alone was not enough**, and that is the transferable result: a
  pair priced at 5-6 elixir was affordable in 2 of ~2,400 decisions. What fixed
  it was making the follow-up GAP a searched axis (1/3/5 s), because the pair's
  cost is paid across the gap. A flat savings charge was tried first and is
  measured DEAD -- do not re-propose it.
- **Win rate: SUPERSEDED. Pooled over five paired runs (200 openings) the combo
  machinery costs about 4 points against a mirror** -- deltas +0.000/-0.031/
  -0.081/-0.031/-0.056, pooled -0.0398, CI [-0.076, -0.004]. It was called a
  null at n=40 and that was a power limit, not a result. Kept on as a
  REPERTOIRE choice (the engine rewards escorted pushes; the teacher still beats
  the C++ heuristic 1.000 and the old teacher 95-5), with `max_combos = 0` and
  `combo_families` as one-line off switches. **The lever is completion: 60% of
  chosen combos leave a first card down for a plan that never finishes.**
- **A control failed and the reason is reusable:** `--seed` did not make
  `prove_combos.py` reproducible, because `ClashEnv::reset()`'s opening shuffle
  was unseeded. Within a run the snapshot pairing is sound; ACROSS runs only the
  deltas were comparable, never the arm levels. **The engine half was fixed on
  2026-08-21** — `ClashEnv::seed()` seeds both generators and re-deals — **but
  `prove_combos.py` still never calls it**, so the caveat holds for the harness
  exactly as it stands today. That migration is item 8 below.

### The economy follow-up: DONE 2026-08-21

`play_margin` 0.05 -> 3.0, plus an overflow taper and a follow-up exemption.
Combo share of plays 2.2% -> 14.4%, the old teacher loses ~94% head to head, and
stage 5 still scores 1.000 against the C++ heuristic. Full write-up in
`DECISIONS.md`, "2026-08-21: the teacher's ECONOMY".

**`w_pos` was the obvious lever and is MEASURED WRONG -- do not re-propose it.**
Swept 20 -> 8 it raises elixir (1.83 -> 2.67) and drives combo share to
1.1% -> 0.0/0.0/0.2/0.0/0.2%. It prunes plays by HP-per-elixir, and an escorted
push (388 HP/elixir) sits below a naked Hog (424), so it kills the combo before
the cheap cards it was meant to replace.

**What is still open, and it is narrow.** The combos that actually complete are
DEFENSIVE (`cheap_defence`, `spell_then_push`, `defensive_stack`); the escorted
win-condition push is 3 of 47. That is a hand-co-occurrence and price problem,
not a scoring one -- the tank and the win condition are both in hand on ~4-9% of
decisions and the pair is the deck's most expensive. Worth knowing before
anyone reads "14.4% of plays are combos" as "the Ice Golem + Hog push is now
standard".

---

## 2. Wire decision-time search into the live loop

**The largest measured gap between the benchmark and real play**, and plausibly
small.

Search is **not** in `perception/live/mvp_loop.py` — verified 2026-08-19: the
neural path builds the observation through `perception_encoder` and calls the
policy head directly. There is no candidate rollout and no engine snapshot in
that path.

So the configuration measured at **0.9225** cannot be run live. Live play gets
the net **greedy**, which measured **0.5200** on the same opponent.

The loop already owns a simulator mirror — `perception/forecast.py` holds a real
`ClashRoyaleEnv` and calls `get_observation_for_team(0)` — which is exactly the
object `_search_action` needs to snapshot.

**Caveat:** both those numbers were measured on the retired Giant-deck net. The
*mechanism* is what transfers; re-measure the magnitude before quoting it.

**Files:** `perception/live/mvp_loop.py`, `perception/forecast.py`,
`python_ai/search/realtime_search.py`, `python_ai/shipping.py`.

---

## 3. Human-replay imitation — extraction is the blocker

The recordings exist (8 matches in `perception/assets/recordings/`). The
`bc_pretrain` `.npz` pipeline is built and verified end to end. The missing step
is `perception/` → that schema.

Self-play discovers strategies but not *the distribution humans play*;
AlphaStar's supervised stage was load-bearing, not optional.

**Blocked by:** the recordings use the Giant deck (Valkyrie, Archers, Minions,
Cannon, Fireball, Giant, Musketeer, Mini P.E.K.K.A) and `DEFAULT_DECK` is now
2.6 Hog Cycle. This tie was knowingly given up on 2026-08-16. Either record new
matches on 2.6, or accept cross-deck transfer as a separate question.

**Files:** `python_ai/trainers/bc_pretrain.py` (`DATASET_SCHEMA`), `perception/`.

---

## 4. Remaining observation gaps

Both are real, both are cheap to state and not cheap to fix.

- **Cells overwrite rather than accumulate** in channels 0–7
  (`obs[idx] = normalizedHp`), so a Skeleton Army collapses to one body.
  `CH_COUNT` mitigates but does not fix it.
- **No card-cycle tracking** — verified 2026-08-19: `model.py` has no cycle
  channel at all, while `teacher.py` carries a working `CycleTracker`. This is
  the single most deck-specific gap, because **2.6 is *defined* by cycling back
  to the Hog faster than the opponent cycles their answer**, and the net can see
  only the 4 cards currently in hand.

Both are engine-side (`extractObservationForTeam`) → propose in
`UPSTREAM_REQUESTS.md` first. Changing `NUM_CHANNELS` **invalidates every
checkpoint**.

---

## 5. `skip_frames = 10` — one decision per second

A hard ceiling on tactical precision. Pulling a Hog with a Cannon and timing an
Ice Spirit are sub-second decisions, so this binds harder for 2.6 Hog Cycle than
it did for Giant beatdown.

Left alone so far because changing it is an **unmeasured throughput/precision
trade**, not because it is fine. The 2026-08-07 movement-speed fix shrank the
damage by ~5× for free (one second now covers ~5× less board).

---

## 6. One deck, mirror matchups

"A great player" implies arbitrary matchups. Phase 1's `random_opponent` and the
scripted bots' randomised decks are partial; phase 2's neural opponents all play
`DEFAULT_DECK`.

---

## 7. Shaping is a hand-designed proxy and caps the ceiling

Non-PBRS terms (`W_TOWER_DESTROYED`, `W_FLAWLESS_DEFENSE`, the spell-value term)
bias the optimum by construction — deliberately, and each is documented with
why. Troop *damage* is also the wrong metric: Clash is decided by kills and
elixir advantage, not HP chipped. Long term these should anneal toward zero.

---

## 8. ✅ DONE (2026-08-24) — engine seeding is applied, VERIFIED, and the last unseedable path is closed

Engine request 7 landed 2026-08-21 (`ClashEnv::seed`). Two Python consumers were
migrated on 2026-08-24, a third path needed C++, and **the verification that was
the whole point had never been run** — the machine it was done on had no Python
3.11, no venv and no built `.pyd`, so nothing importing the engine executed there
at all. It was run on 2026-08-24 on a box that has all three. Both checks pass.

**Migrated consumers** (in the read-only tree, at explicit instruction):

- `python_ai/envs/gym_wrapper.py` — `reset(seed=...)` accepted a seed and
  dropped it. `super().reset(seed=seed)` seeds the *wrapper's* `np_random`,
  which this env reads nowhere. Now forwards to `self.game.seed(seed)`, guarded
  on `is not None` so a run does not collapse to one repeated episode.
- `python_ai/eval/prove_combos.py` — five harnesses built each opening with
  `CE(...).reset()` and never called `seed()`. All five now use
  `.seed(args.seed + ENGINE_SEED_OFFSET + i)`; `seed()` ends in `reset()`, so it
  is a drop-in.

**VERIFIED 2026-08-24 — both checks, with their controls:**

```
two envs, reset(seed=7):   observations identical        True
                           hand team 0 identical         [72, 7, 15, 40]
                           hand team 1 identical          [25, 7, 15, 33]
a third env, reset(seed=8): differs from seed 7           True   <- non-vacuous
```

`prove_combos --combo-ab --n 6 --seed 300`, run twice, is **bit-identical**:

| | run 1 | run 2 |
|---|---|---|
| combos OFF | dec 2099, elixir 3.39/p90 6.70, plays 282 | identical |
| combos ON | dec 2160, plays 314, proposed 824, chosen 58, completed 27 | identical |
| levels | off 0.667 → on 0.667 | identical |
| split | 2 better / 3 worse / 1 tied | identical |

Only `ms/dec` moved, which is wall-clock noise. **The OFF arms agree on LEVEL,
not merely on delta** — the acceptance criterion this item was written around.

**So the old rule is LIFTED.** Across runs at a fixed seed, arm LEVELS are now
comparable, not only deltas. That rule existed because the 2026-08-20 combo
ablation's untreated arm moved between runs; it cannot now.

**The third path is closed too — `sample_random_deck(seed=...)` (was UPSTREAM
item 23C, applied 2026-08-24).** It drew from a function-local
`static std::mt19937` that `ClashEnv::seed` could not reach, so a run with
`randomize_opp_deck=True` had a reproducible hand, cycle and heuristic roll and
a still-random opponent deck — the largest of the four variance sources. A
seeded call now builds a PRIVATE generator instead of seeding the static,
because the static is process-global and at `num_envs = 8` every env interleaves
draws from it: seeding it would only reproduce for a fixed construction and call
order. Zero-argument calls are bit-for-bit unchanged.
`python_ai/tests/test_engine_seeding.py` pins reproducibility, a distinct-seeds
control, order-independence, and no-seed compatibility.

---

## Engine requests — the backlog is CLOSED (2026-08-24)

`perception/UPSTREAM_REQUESTS.md` and `perception/BOT_REQUESTS.md` were worked
to empty on 2026-08-24 and are now 0-byte files. All 25 upstream items and all
8 bot items were verified applied, decided, or implemented. **Their full text is
archived in `DECISIONS.md` under "ARCHIVE"**, with headings kept intact so the
112 references that cite them by number still resolve — "UPSTREAM_REQUESTS.md
item 13" resolves to "UPSTREAM item 13" there.

Do not re-open a numbered item without reading its archived entry first: several
were re-proposed in the past after their status line went stale, which is the
specific failure that audit note existed to stop.

### What was implemented during the sweep

- **UPSTREAM item 17 — `CombatEntity::getTicksOnTarget()`.** One const accessor,
  resolved minimally: of the eleven the item tabled, only `ticksOnTarget` has a
  genuinely lossy behavioural proxy (`getDamagePerTick()` collapses it into ≤4
  ramp buckets, and `rangeFalloff` makes the stage inseparable). Everything else
  stays behavioural on purpose. `tests/core/test_snapshot_timing_state.cpp`.
  Additive and const — NOT gameplay-affecting.
- **UPSTREAM item 20 — the replay now writes each entity's `name`.** The item's
  own diagnosis ("spawned entities carry no cardId") was FALSE: spawn-children
  carry distinct negative ids (−1…−48) and already carried the right name; the
  logger simply never wrote it. Fixed in `GameLogger.h` plus a viewer branch,
  which is far smaller than the `spawnedByCardId` the item proposed and actually
  names the child rather than its parent. `cardId` untouched, so stats
  attribution and reward shaping are bit-identical.
  `tests/core/test_game_logger_entity_names.cpp`.
- **UPSTREAM item 23C — `sample_random_deck(seed=...)`.** The third `mt19937`,
  which `ClashEnv::seed` cannot reach. A seeded call now gets a PRIVATE
  generator rather than seeding the process-global static, because at
  `num_envs = 8` a shared stream is only reproducible for a fixed call order.
  Zero-argument calls are bit-for-bit unchanged.
- **`tools/audit/verify_pyd.py` — a false negative that could never pass.** It
  checked `hasattr(cre, "step_self_play_fast")` against the MODULE when that is
  a method on the `ClashRoyaleEnv` CLASS, so the post-build gate CLAUDE.md tells
  you to run before every training run had reported FAILED on healthy builds
  since 2026-08-23. The worst failure mode a gate has: it teaches you to ignore
  it.

### The live residue — this is the part that is still WORK

- **Channels 0-7 assign rather than accumulate** (was BOT item 3). Agreed by
  both sides, one line in `ClashEnv.h`'s `extractObservationForTeam`:

  ```cpp
  obs[getIndex(channel, y, x)] = normalizedHp;                       // now
  obs[getIndex(channel, y, x)] = std::max(obs[...], normalizedHp);   // proposed
  ```

  Makes channels 0-7 mean "the strongest unit in this cell" and consistent with
  `CH_DPS`/`CH_RANGE`/`CH_SPEED`, which already take the max. Summing would be
  wrong — three Skeletons would read like a PEKKA. No layout or size change, so
  checkpoints still LOAD, but observation SEMANTICS shift, so it is
  **deliberately queued for a clean restart / the next intentional observation
  change** (decision reaffirmed 2026-08-24). Also CLAUDE.md open problem 3.
- ~~**`live/adapter.py` still reads tower HP from the BAR**~~ (was BOT item 7).
  **WIRED 2026-11-09**: `live/tower_hp.py` reads each Princess numeral with
  `readers/tower_numerals.py` and converts it to the fraction GameState wants
  by learning each tower's maximum through the match. That is the highest
  value read at least twice, so one misread glyph cannot set the ceiling.
  `build_game_state(..., tower_hp=tracker)`; `mvp_loop` resets it at match
  start, and `--tower-bar-only` is the control arm. The bar reading stands
  wherever the numeral fails, and on any frame that is not 549x976, the
  templates' size. Tested on the reference frame: a 0.0 bar on both enemy
  Princesses, the case the bar reader failed live, becomes measured at 2030 of
  2030. Still open: the Kings stay on `king_hp.py`'s bar; ALLY numerals are
  unvalidated (the templates were accepted on enemy towers only); a loop started
  mid-match reads fractions high until a reset.
- **Perception-shaped observation noise stays DEFERRED** (was BOT item 1),
  behind the sensor's own error: ~15% of detected units are misnamed (`knight`
  worst; one `minipekka` was the enemy Princess tower) and card identity agrees
  with the elixir ledger only 33.8% of the time. Training a policy to tolerate
  that would cost real capability and buy nothing once the sensor improves.
- **UPSTREAM item 18 stays ACCEPTED / will-not-fix** — troops deadlock in the
  concave pocket between two buildings, 7 stalls per 342,563 unit-ticks, none on
  a bridge, pinned `[!shouldfail]` in `tests/core/test_navigation_wedge.cpp`.
  Reopen if the rate rises, a stall appears near a bridge, or rollout throughput
  stops being the binding constraint on path planning.
- **UPSTREAM item 8 stays "change nothing"** — Fireball 689 vs Musketeer 721 is
  faithful to the real game, where Fireball needs chip damage on top to kill a
  Musketeer. Under the current 2.6 Hog Cycle deck the awkward EV is if anything
  sharper than the item described (its table lists the retired Giant deck): the
  only clean Fireball kills in the mirror are Skeletons and Ice Spirit, both
  1 elixir. Reach the behaviour through shaping, not by editing the card.

---

## Perception-side open work

From `perception/README.md` and `perception/BOT_REQUESTS.md`.

1. **Stage 3 — opponent placement detection is blocked on data.**
   `detect/placements.py` raises. Needs the next recording batch.
2. **Card identity is measurably wrong.** The icon template agrees with the
   elixir ledger on card cost only **33.8%** of the time (328 in-match plays)
   and over-predicts Giant at 35% against a 12.5% prior.
3. **Phase boundaries unknown.** `clock/match_clock.py` raises
   `PhaseScheduleUnknownError` until real single/double/triple/overtime
   boundaries are supplied.
4. **Card map review — 52 rows.** 41 Evolution pairings and 11 ids ≥ 165 need
   confirming against the build being recorded.
5. **The ledger/`unconfirmed` mismatch.** 5 of 28 post-fix placements still go
   unconfirmed. Remaining suspects: the ~1.6 s decide→land round trip, and the
   integer elixir reading. Measure with `tools/placement_truth.py`'s oracle
   rather than the ledger, since the ledger is the thing under suspicion.
   **Do not re-open "the game refuses our placements"** without new live
   evidence — measured at 0/28 across two matches.
6. **Train against perception-shaped observation noise** (`BOT_REQUESTS` item 1)
   — reasoned, not measured. Deferred: harness yes, training change not yet.

---

## Deliberately NOT on this list

Recorded so they are not re-proposed. Each was measured, not assumed.

- **Observation channels 0-7 max-instead-of-assign** (the queued "clean restart"
  change). Measured 2026-09-15 against true per-tick entity HP: the 2.6 deck hides
  0.8% of troop HP, a control deck 1.7%, a swarm deck 21.3% -- but a max rule would
  recover only ~2.3 points of that (78.7% -> 81.0% represented), because the loss
  is one value per cell, not the write order. Not worth changing every HP estimate
  the teacher and the advisor read. A real fix is a different encoding (a summed
  HP channel next to CH_COUNT), which is an observation change to price on its own.
- **A fifth Hog-specific policy mechanism.** Four returned null. The open
  question is the engine's offence/defence cost balance, and deploy time was the
  answer to it — item 1 is the follow-through, not a fifth mechanism.
- **Re-distilling search into a cured seed.** Refuted three ways on 2026-08-16
  (conditional lift −0.0032, selectivity 0.92, paired A/B p = 0.608). Search and
  the placement cure repair the same weakness and do not stack.
- **Scaling the distillation dataset.** Actively harmful — selectivity falls
  3.07 → 2.31 → 2.17 as coverage rises.
- **Re-adding heuristic exposure to the PFSP pool.** Already 20.8% realized, and
  it regressed anyway.
- **A from-scratch AlphaZero loop with the current search module.** Inert at
  init — search scores candidates with the net's own critic, so at random init
  the expert is not an expert (21.5% deviation, zero gain).
- **The soft/neighbourhood advisor target (A1).** Measured neutral-to-worse.
  Resolution was the binding constraint, not target softness.
- **Re-enabling the exploiter.** Off since 2026-08-11. Its documented re-enable
  precondition is an engine/shaping change, not a Python one.
- **Penalising back-row or low-shot structures.** `P(shots ≤ 3)` was **100.0%**,
  so the predicate has zero variance and no spatial gradient. *A penalty cannot
  move a distribution with no mass to move.*
- **Leading a spell target.** `lead=0` captures 75.5% of achievable value,
  `lead=10` only 52.4%. `tactics.py` defaults to 0; do not "fix" it.
