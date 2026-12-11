# Continued V5.9.1 training

The Stage A continuation loaded the 50,960-tick actor, critic, optimizer, generator states and rollout counters from commit `ab07bff`. The initialized actor, 11,796-, 25,791- and 50,960-tick milestones, earlier selection and final evaluation are retained. The original progress manifest is copied to `artifacts/v591/continuation/stage-a-50960.json`. No automatic promotion writes to the Arena best checkpoint. A0 remains the official champion.

## Live run

The trainer, supervisor and evaluator are separate local processes. The supervisor reads a matching checkpoint-manifest pair before capturing a recovery copy. It rotates three recovery files, advances only after Stage A exits at 100K with finite weights and recent normal-start mission progress, and derives the Stage B time limit from the remainder of the original 28,800-second budget. Stage B writes to its own output path. It keeps 17 Farming and 25 Navigation anchors while gradually increasing 25 and 31 Farming and Light. The supervisor checks like-for-like normal-start Light strata before considering an extension past 250K. It compares recent and early results at the same map sizes and records that decision.

- Live status is `artifacts/v591/continuation/status.json`.
- Persistent stdout and stderr are `stage-a.log`, `stage-b.log` and their corresponding `.stderr.log` files in the same directory.
- `python scripts/v591_continuation_curves.py` refreshes the cohort, per-batch, and development CSV summaries. Normal starts, resets, size, difficulty and greedy/sampled modes are separate.
- Stage B watches `artifacts/v591/continuation/stop-training`. Creating that file asks it to finish its current batch and checkpoint. The already-launched exact Stage A command completes its current target independently.

## Development and opportunity audit

The new panel fixes 32 fresh layouts across 17, 25 and 31 Farming and smaller 25 and 31 Light diagnostics. All arms use Hunger-only, starvation stride 2, static walls and the physical board. The warm start, 25K, 50K and subsequent checkpoints run in sampled and greedy mode. Frozen C2 has one deterministic result per seed and supplies the paired reference for both. The evaluator resumes completed jobs and verifies each checkpoint hash. The prior final test seeds are reserved.

The tool audit separates legal agent-ticks, summed assigned policy mass, selected actions, issued actions after C2, and simulator execution events. This distinction matters when a legal action such as pack is repeatedly available but almost never chosen. Actual board events are compared with initialization before attributing changes to PPO.

Stage B interleaves complete episodes with captured legal world snapshots. Failed reset searches are counted as ordinary starts with prefix work recorded separately. In addition to first key custody, reset targets include stocked pantry access, a carried ration with an eligible hungry recipient when found, and an actual accepted local commitment. The frozen prefix plays the existing rules and earns no PPO reward. If no recipient opportunity is reached, a naturally produced carrying state can serve as a distinct fallback. The learner owns all subsequent actions. In pantry or carrying resets, the tool distribution uses temperature 1.25 for at most 48 ticks when pack or give-food is legal. This widens exploration across legal tools, with no scripted selection, reward bonus, or actor architecture change. PPO uses each head's actual behavior temperature. Normal play and all evaluations keep the stored policy temperature.

## Commands

Run from the repository root. Resume only after the previous writer for the same checkpoint has exited.

```powershell
python -m maze.v591_train --ticks 100000 --seconds 28800 --workers 8 --batch 8 --epochs 1 --resume
python -m maze.v591_train --out artifacts/v591/continuation/stage-b.pt --ticks 250000 --seconds 28800 --workers 8 --batch 8 --epochs 1 --stage b --resume --stop-file artifacts/v591/continuation/stop-training
python -m maze.v591_panel --arm c2 initial 25k 50k 100k --workers 4
python scripts/v591_opportunity_check.py
python scripts/v591_continuation_curves.py
python -m maze workbench --port 8792
```

To initialize the first Stage B run without the supervisor, copy the immutable `actor.100000.pt` to the Stage B output path and append `--advance-stage` to the second command. Resuming an existing Stage B state does not need that flag. Use the remaining local budget for the next invocation.

## Reachable-opportunity check

The small prefix audit used six normal-spawn worlds and sampled 48-tick continuations from the 50,960-tick actor. It reached both pantry opportunities and both accepted commitments. The two assistance searches found actual carried rations but did not reach the more stringent hungry-recipient target. Their carrying snapshots still offered six legal transfer-agent-ticks during the learned tail. Across the six probes, 23 tool decisions used the widened reset distribution. No packing or food transfer executed. This distinguishes reachability from learned willingness and measures the remaining coverage gap.

A separate temporary checkpoint smoke run advanced a copy of the 50,960-tick state into Stage B. It wrote a coherent checkpoint and rotating recovery copy at 51,648 ticks and 722 optimizer updates. The smoke run is excluded from the main milestone counts. The Python regression suite passed 191 tests.

## Stage A milestone

The exact resume command reached 100,817 cumulative environment ticks and 1,382 cumulative optimizer updates. The continuation added 49,857 ticks, 672 updates, 208 complete training episodes, 190,890 active-agent ticks, and 169,203 sampled actor records in 1,363.96 seconds on CPU (36.55 ticks/s). These are on-policy curriculum outcomes. The publication checkpoint contains the actor, critic, optimizer and RNG state. Crossing 100K is a training milestone and does not qualify a new champion.

| Start | Map | Preset | Episodes | Full escapes | Key deliveries |
| --- | ---: | --- | ---: | ---: | ---: |
| Normal | 17 | Farming | 44 | 40 | 44 |
| Normal | 17 | Navigation | 41 | 41 | 41 |
| Normal | 25 | Farming | 42 | 31 | 41 |
| Normal | 25 | Navigation | 44 | 30 | 42 |
| Reset | 17 | Farming | 8 | 7 | 8 |
| Reset | 17 | Navigation | 11 | 11 | 11 |
| Reset | 25 | Farming | 10 | 7 | 10 |
| Reset | 25 | Navigation | 8 | 7 | 8 |

The supervisor observed 27 full escapes and 32 deliveries in 33 recent normal-start episodes, confirmed finite metrics and weights, and launched Stage B with the remaining local budget. Stage B retains the same reward, Hunger-only physics and factorized actor. The fixed development panel is independent of this transition decision.

## Stage B interim publication

`artifacts/v591/continuation/stage-b-publication.pt` is a verified resumable copy taken at 108,231 cumulative ticks and 1,478 updates. The live trainer writes separately to `stage-b.pt`. Through this publication the new stage ran 7,414 environment ticks, 96 optimizer updates, and 16 complete episodes in 368.75 seconds (20.1 ticks/s while development evaluation was also running). Normal starts completed 7/13 full escapes and 11/13 key deliveries. Authentic reset starts completed 1/3 full escapes and 3/3 deliveries. The three resets were pantry, carrying, and commitment.

The first 16 Stage B episodes contained 1,132 legal pack-agent-ticks and four legal transfer-agent-ticks. The summed assigned masses were 0.209 for packing and 0.059 for transfer. Neither action was issued or executed in that sample. The bottleneck remains both coverage of useful assistance and very low pack selection probability. Board reads and publications executed, and comparative early-checkpoint results are required before attributing board use to PPO.

`development-progress.json` is a partial fixed-panel snapshot. In its completed 17 and 25 Farming cells, C2 achieved 7/8 and 3/8 full escapes. At 50K the learned policy reached 2/8 and 1/8 greedy, and 8/8 and 7/8 sampled. The initialization reached 3/8 and 0/8 greedy, and 7/8 and 6/8 sampled. These eight-seed cells are development evidence. The remaining rows and later checkpoints are evaluated by the independent queue.

Browser smoke verification passed for the Hunger-only HUD, starving Runner recovery, Daily Debrief, the legacy 41 × 41 WebGL replay, strategic inspector and real browser-generated matches. Historical recordings remain playable. The Arena preview at port 8793 uses the historical selected checkpoint.

To restore the interim Stage B checkpoint on another checkout, copy `stage-b-publication.pt` to `stage-b.pt` in the continuation directory, then use the Stage B resume command above. Prefer the most recent intact live checkpoint when it is available.

## Strong-night Arena preview

The replay `current-31-strong-night.json` is a sampled 31 × 31 Hunger-only match from the 100,817-tick checkpoint. It uses a separate demonstration seed, two daytime creatures and seven active at night. At tick 126 the Guardian restrains an adjacent creature for three ticks. All five Runners were eliminated by tick 386. This recording shows a current learned checkpoint executing real actions under nighttime pressure. It is outside the fixed development panel and is a demonstration of replay and encounter behavior.

```powershell
python -m maze.v591 --size 31 --seed 124591067 --preset strong-night --runner born-learned --checkpoint artifacts/v591/actor.100000.pt --sample --out artifacts/v591/recordings/current-31-strong-night.json
```

## Matched relay replay

Development seed 105591452 uses the same 17 × 17 Farming layout, Hunger-only physics and greedy policy execution for both checkpoints. At 50,960 ticks the team spends 208 inhabitant-ticks farming, never unlocks the exit and ends with all five alive inside. At 100,817 ticks Nettle sends the exit position at tick 61, Fen relays it at 64, and Sable relays the same report at 67. The key custody lease had expired at tick 52. Fen acquires the dropped key at 65 and opens the exit at 83. All five have escaped by tick 112. The relay is directly recorded. This selected seed does not isolate its causal contribution to the outcome.

```powershell
python -m maze.v591 --size 17 --seed 105591452 --preset farming --runner born-learned --checkpoint artifacts/v591/actor.50000.pt --out artifacts/v591/recordings/dev-17-greedy-50k.json
python -m maze.v591 --size 17 --seed 105591452 --preset farming --runner born-learned --checkpoint artifacts/v591/actor.100000.pt --out artifacts/v591/recordings/dev-17-greedy-100k.json
```

## Completed 250K block

Stage B completed at 253,215 cumulative environment ticks and 3,235 updates. Completing the last eight-rollout batch took it past the round-number target. Stage B added 152,398 environment ticks, 1,853 updates, 344 complete rollouts, 538,693 active-agent ticks and 469,179 sampled actor records in 5,343.60 seconds on CPU (28.5 ticks/s). The continuation from 50,960 added 202,255 environment ticks and 2,525 updates in about 1 hour 52 minutes of trainer time.

Normal starts produced 138/282 full escapes and 217/282 key deliveries. Authentic resets produced 24/62 full escapes and 49/62 key deliveries. Nine packs executed in normal starts and four in resets. All three food transfers occurred in assistance resets. The outcomes and exposure were logged separately in the cohort CSVs.

The independent 32-layout development panel finished all 352 scheduled runs. Frozen C2 was deterministic. Learned checkpoints were evaluated in both modes. No final-test seeds were used.

| Policy | Greedy full escapes | Sampled full escapes | Sampled individual escapes | Sampled key deliveries |
| --- | ---: | ---: | ---: | ---: |
| Frozen C2 | 10/32 | — | — | — |
| Initialization | 3/32 | 14/32 | 96 | 24 |
| 50,960 | 3/32 | 17/32 | 101 | 24 |
| 100,817 | 6/32 | 18/32 | 106 | 24 |
| 253,215 | 4/32 | 18/32 | 107 | 25 |

Sampled Farming at 25 improved from 6/8 at 100K to 8/8 at 250K. Sampled Farming at 31 fell from 4/8 to 2/8. Three matched sampled wins and three matched sampled losses cancel at panel level. Greedy lost two full escapes relative to 100K. No checkpoint earned a full escape in the eight Light layouts. All six final sampled packing events came from Sable in one 31 × 31 Light layout. Sable consumed them at the pantry without departing between meals. This was repeated local consumption with no observed expedition benefit. No food transfers occurred across the development panel.

The predeclared 500K gate compared same-size early and recent normal-start Light rollouts. Full escapes remained zero. Key delivery rose from 3/9 to 8/19 on 25 and from 4/8 to 7/12 on 31. Both gains were below the 15-point threshold and the trainer exited successfully at 250K. A0 remains the official champion and the earlier Arena selection is retained.

The full panel is `development-final.json`. The completion decision is `qualification.json`. `stage-b.250000.pt` contains the actor, critic, optimizer, RNG state and curriculum counters. `stage-b-final.json` verifies that published checkpoint. The checkpoint was checked against the live final state, including tensors and optimizer slots. To resume the archived state without overwriting it, copy it to `stage-b.pt` and use the Stage B resume command with a new higher tick target if a later experiment justifies continuation.

In `dev-31-light-rations-250k.json`, Nettle proposes a joint exploration objective at tick 138 and Sable accepts at 141. Both reach the agreed field target by 143 while pursuing independent Board and Plant goals. This is incidental completion. Ember unlocks the exit at 207. The match finishes with three survivors and two escapes. The pantry sequence starts at tick 699. The replay reconstructs from the 250K milestone on development seed 105595339.
