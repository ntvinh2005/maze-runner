# THE MAZE V2 · Cognitive pilot

## A. Baseline preservation

The workspace has no Git metadata, so no branch or commit was available. The source fingerprint collected before the edits was `9d2f04be5cd9f546a003d3fc151fc2976175b1b79cb839f0a725bdf4bd9bd3b5`. [Per-file hashes](../artifacts/v2/baseline-source.json). Existing checkpoints, evaluation records, and historical replays remain in place. New pilots use separate output paths. The cognitive pilot has its own world configuration and separate CLI.

## B. Learning audit

On the original rules and seeds with stochastic action selection, imitation reproduced **13/32 validation and 9/32 test**. PPO after imitation reproduced **7/32 validation and 5/32 test**. The radio checkpoint reproduced **8/32 test**. Its apparent in-memory mismatch comes from integer signal-count dictionary keys becoming strings in JSON.

The recurrent audit reconstructs contiguous chunks from their stored starting hidden states, masks inactive steps and padding, and checks combined movement/radio log-probabilities against the rollout to within 2e-6. Existing tests cover terminal and truncated-return examples, independent recurrent states, finite losses and gradients, frozen opponents, and checkpoint resume. The rollout uses complete episodes. The existing runner critic is decentralized. Inactive steps are excluded from the loss; bootstrap values near an agent's exit and the effect of shared credit assignment remain open diagnostic targets.

PPO now supports sampled minibatch KL early stopping and logs terminal, potential shaping, damage, and shelter separately. Historical settings omit the target KL and retain their previous behavior. On the same 32 validation episodes, a KL-only run at 0.0003 reached **1/32**, and lower LR 0.00005 with the same KL threshold reached **0/32**. The first run used the default LR because the initial configuration edit failed to add the field. It is retained and labeled KL-only. Both use seed 53 and the original imitation checkpoint.

On 1,373 active decisions from 32 fixed scripted shelter trajectories, movement KL from the imitation policy was 0.1235 after historical PPO and 0.3252 after lower-LR PPO. Agreement with the teacher fell from 90.7% to 86.8% and 77.3%, respectively. The local KL stop constrains within-update drift from the rollout, while the diagnostic compares accumulated drift from initialization. These measurements confirm drift and degradation on tested runs. They do not identify the cause. No reward farming was established. The original shelter teacher uses privileged pathfinding. The new imitation pilot labels learner-visited states using exactly the candidate paths the learner has available.

## C. Architecture and information boundary

V0 is the unchanged CNN–GRU movement/radio policy. The V2 goal and primitive pilot models each have 1,282 parameters. A small network scores candidates using type, relative location, known route length, visits, health, time, artifact/gate signals, known Glade distance, and proximity to recent direct threat evidence. The value network averages valid candidate features. V2 does not use a new CNN encoder or learned recurrent state.

Each Runner maintains a separate sparse map keyed by spawn-relative coordinates. The adapter provides only executed displacement, the existing legal 7×7 crop, health, and the public possibility of a maze edit. No position, cell, or path from the spectator map enters the planner. The map retains observed geometry and landmarks, marks older geometry uncertain after a public edit window, and replaces entries after observation. Direct threat evidence expires after six ticks. The last 24 event entries are retained. Radios remain available to legacy policies. Cognitive pilots do not use radio intentions or remembered reports.

Breadth-first search supplies shortest routes over observed traversable cells. It does not route through unknown cells. Candidate types include waiting, reachable frontiers, Glade, relics, exits, and plates. The learned policy chooses candidates. Each goal lasts at most ten ticks and can end early on arrival, invalidation, inactivity, or terminal episode state. Routes are recomputed from personal knowledge. The primitive comparison uses single-tick actions with memory-derived features.

A goal decision stores its candidates, selected probability and log-probability, duration, and discounted interval rewards. One gradient sample represents each executed decision. With a decision at t ending at t+τ, the Monte Carlo target is the interval's discounted reward plus γ^τ times the realized remaining team return. The same objective credits an escaped Runner with subsequent team outcomes. The pilot uses an on-policy actor-critic objective with Monte Carlo returns. It does not use PPO ratios for high-level goals. The DAgger-style run collects states using its current policy and trains only on heuristic labels for those states, one batch at a time.

## D. Cognitive benchmarks

| Benchmark | Setup | Measured result |
| --- | --- | --- |
| B1 Backtrack | Eight straight corridors, lengths 5–12, local 7×7 observations and movement feedback | Personal map planner finds Glade **8/8** with optimal route length. Current crop only **0/8**. |
| B7 Reconfiguration | Eight two-lane corridor fixtures. A previously known route is blocked and then directly observed. | Legal alternate route **8/8**; all remote Glade cells marked uncertain after the possible edit. |
| B9 Size transfer | 32 held-out seeds, rooms family, 13×13 with the same pilot horizon | DAgger-style goal checkpoint **0/32** full escapes. |

B1 and B7 are controlled simulator-like fixtures that test the memory and planner, not learned strategic intelligence. B2–B6 and B8 standalone benchmarks were **NOT RUN**. B9 topology-family-only transfer was **NOT RUN**.

## E. Training and evaluation

All pilots used the CPU with two PyTorch threads. The cognitive pilot is a distinct 9×9 small survival curriculum with one relic, no plates, and static Administrator. The cognitive models used seed 61 and 160 training episodes each. Validation measures 64 matched seeds, and the separate matched test split has 128 episodes where shown.

| Configuration | Env ticks | Runner transitions | Wall time | Validation | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| V0 imitation checkpoint, transferred to pilot | — | — | — | 11/64 | NOT RUN |
| Spatial features + primitive policy | 10,923 | 30,177 | 24.61 s | 0/64 | NOT RUN |
| Spatial map + BFS + learned goals, actor-critic | 9,424 | 25,075 | 18.84 s | 1/64 | NOT RUN |
| Spatial map + BFS + learned goals, DAgger-style | 9,050 | 24,287 | 13.36 s | 39/64 | 59/128 |
| Same map and BFS, heuristic goals | — | — | — | 57/64 | 112/128 |

The policy families saw equal episode budgets in training, but differing completed tick counts and wall times. Historical and conservative PPO comparison refers to the original survival task, outside the cognitive pilot. KL-only used 12,726 ticks, 37,097 Runner transitions and 14.18 s. Lower LR plus KL used 12,007 ticks, 38,186 Runner transitions and 12.93 s. Both use the final checkpoint for validation. No test runs were selected for these two variants.

## F. Ablations

Ablation keeps exact spawn-relative displacement but clears the retained map, visits, and direct threat memory before each observation. This changes both candidate availability and features, and may create out-of-distribution inputs.

- Actor-critic goals on paired validation seeds: **1/64 full memory**, **1/64 current crop only**.
- DAgger-style goals on paired test seeds: **59/128 full memory**, **84/128 current crop only**. Of the paired cases, five succeeded only with memory and thirty succeeded only with the crop-only intervention. Runner-level escape fractions were 75.0% and 68.75%, respectively. This policy and ablation perform differently on team escape and individual escape.
- V2 radio, threat-only ablation, recurrent resets, and intention sharing: **NOT RUN**. The V0 radio controls remain available.
- PPO with a behavior-cloning penalty, centralized critic, future prediction, policy burn-in, new dynamic-maze training, and adversarial co-evolution: **NOT RUN**.

## G. Scientific findings

Memory storage and alignment were verified in tests. The controlled backtrack fixture shows that retained information enables a route unavailable to a cropped planner. On the same world state and local observation, removing retained history changed the learned actor-critic's argmax goal in **9/16** validation decisions, with mean total-variation distance **0.445** over the union of candidate identities. This is evidence of influence on the implemented policy interface, including changing available candidates. It does not establish superior goal selection. The DAgger-style checkpoint's full-team results are worse with persistent memory than with this crop-only intervention. No claim of beneficial emergent cooperation or improved map transfer is supported.

## H. Workbench

Cognition View adds **World**, **Runner knowledge**, and **Side by side** in the existing Arena. It displays recorded geometry, unknown space, potentially stale cells, visited marks, direct threat evidence, route, candidate scores, and memory events. The replay stores selective cognitive snapshots and decisions, including actual duration and termination reason. Legacy replays show “Not recorded” for cognitive data. A dedicated cognitive intervention screen and visualized intention sharing are not implemented. Existing video export remains available; this assignment produced no video.

[Browser screenshot](../artifacts/v2/cognition.png) · [Learned test replay](http://127.0.0.1:8765/workbench/index.html?replay=v2-dagger-test#arena) · [Actor-critic pilot replay](http://127.0.0.1:8765/workbench/index.html?replay=v2-goals#arena)

## I. Verification

Final pytest run: **41 passed**. Deterministic simulator reconstruction passed on 35 replay files. Browser checks exercised side-by-side cognitive playback, candidate probabilities, and the legacy fallback. The mobile test exposed horizontal overflow in the recording picker after adding long replay names. The picker was resized, then the full browser suite and production build passed.

## J. Hardware and performance

Windows on an Intel64 family 6 model 154 processor, 20 logical CPUs, about 25.4 GB system RAM. PyTorch 2.12.0+cpu, CUDA unavailable in that installation. End-of-run process RSS for the cognitive pilots was about 291–298 MB, not a measured peak. Goal actor-critic averaged about 500 environment ticks/s including training, primitive about 444, and DAgger-style goals about 677. These concurrent runs are exploratory throughput samples.

Single-world microbench on 2,500 iterations per call measured approximately 25 μs per static world step including periodic reset, 186 μs per one-agent observation update, 85 μs for candidate generation including BFS, and 59 μs for one small CPU actor forward. The benchmark units differ and should not be added into a training throughput estimate. Optimizer-only timing was **NOT RUN**. At these measured end-to-end rates, a 100k-tick run is roughly 2.5–4 minutes on this machine, assuming similar conditions.

## K. Commands

From the existing project folder in PowerShell:

```powershell
python -m maze evaluate --config configs/survival_training.json --runner-checkpoint artifacts/runs/survival-imitation/weights.pt --admin static --device cpu --episodes 32 --split test --stochastic --out artifacts/v2/validation-recheck.json
python -m maze.cognitive_bench --out artifacts/v2/memory-bench.json
python -m maze.cognitive_run train --mode goals --dagger --episodes 160 --seconds 45 --out artifacts/v2/goals-dagger-new.pt
python -m maze.cognitive_run evaluate --mode goals --checkpoint artifacts/v2/goals-dagger.pt --episodes 128 --split test --out artifacts/v2/eval-new.json --replay artifacts/replays/v2-dagger-new/episode.json
python -m maze.cognitive_run evaluate --mode goals --checkpoint artifacts/v2/goals-dagger.pt --episodes 128 --split test --ablate --out artifacts/v2/eval-ablation-new.json
python -m maze.cognitive_intervention --checkpoint artifacts/v2/goals.pt --out artifacts/v2/intervention-new.json
python -m maze.cognitive_run train --mode goals --dagger --seed 61 --resume artifacts/v2/goals-dagger.pt --episodes 200 --out artifacts/v2/goals-dagger-resumed.pt
python scripts/build_workbench.py --out dist
python -m maze workbench --port 8765
```

## L. Recommended next experiment

Hold the initial Runner states, model weights, planner, and seeds fixed. After relic collection, compare the full personal map with a control that retains only geometry required for already-known exit routes and suppresses other remembered target candidates. Log goal switching, duplicated waiting, and the five-versus-thirty discordant paired outcomes. This isolates whether additional remembered places compete with timely escape decisions before increasing training compute.

