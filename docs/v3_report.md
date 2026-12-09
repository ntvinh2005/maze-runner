# THE MAZE V3 — Gameplay and Intelligence

Baseline `6dfb43d3343486777c248dbb2eb07310473a9d8f`. V3 was developed on `v3/gameplay-intelligence`. V0–V2 configs, artifacts, and checkpoints remain available. Video and model weights are local artifacts. Replays and experiment JSON are in Git.

## A. What the team can now do

The strongest cooperative Runner checkpoint learned from an information-matched teacher whose decisions were labeled on learner-visited states. In the real 17 × 17 replay at seed 2,000,000,002, Ember starts a Glade goal at tick 34 and reaches shelter at tick 40, four ticks before the night transition. Later, the team activates the two plates at tick 80 and all four escape at tick 110. At seed 2,000,000,029, a change at tick 44 invalidates Nettle's route. Nettle observes the blockage and replans at tick 45, and the team escapes at tick 60. These are selected individual examples. The aggregate results below include failures.

Threat locations come from legal crops and received messages. A new threat can trigger a new goal decision, and risk-aware routing can avoid recent danger evidence. The BFS control below gives the measured comparison for the navigation change. The replay does not establish that the route used in any one encounter caused the outcome.

## B. Held-out results

Rows within each matched comparison use the same rules, seeds, and Administrator setting. Greedy Runner choices were used for both versions. Survival means the fraction of Runners not eliminated, including those who escaped. The evaluation JSON includes individual outcomes and Wilson intervals.

| Scenario | Runner | Full-team escapes | Individual escape | Survival | Puzzle completion |
| --- | --- | ---: | ---: | ---: | ---: |
| 9 × 9 V2 survival pilot | V2 | 26/64 | 72.3% | 96.1% | — |
| 9 × 9 V2 survival pilot | V3 imitation | **61/64** | 97.3% | 97.3% | — |
| 9 × 9 V2 survival pilot | V3 plus policy gradient | 61/64 | 97.3% | 97.3% | — |
| 13 × 13, same survival rules and rooms family | V2 | 0/32 | 3.9% | 100.0% | — |
| 13 × 13, same survival rules and rooms family | V3 transferred from 9 × 9 | **23/32** | 82.0% | 98.4% | — |
| 13 × 13 with plates and random legal shifts | V2 | 0/48 | 2.6% | 50.0% | 16/48 |
| 13 × 13 with plates and random legal shifts | V3 | **42/48** | 90.1% | 92.7% | **44/48** |
| 17 × 17 mixed layouts, plates and random legal shifts | V3 transferred from 13 × 13 | 19/32 | 77.3% | 89.1% | 28/32 |
| 17 × 17 mixed layouts, plates and random legal shifts | V3 adapted on 17 × 17 | 19/32 | 76.6% | 82.8% | 28/32 |

The 9 × 9 and size-only 13 × 13 comparisons use the historical V2 rules, including radio off. The 13 × 13 living scenario enables radio, two relics, pressure plates, and wall edits, for both versions. V2's existing cognitive controller has no radio integration. The extra 17 × 17 training did not improve held-out team escape. The 13 × 13 checkpoint was used for the featured 17 × 17 replay.

On the 48 living seeds, the **same V3 checkpoint** escaped in **42** games with full radio, **28** when goal announcements were suppressed, and **25** with radio fully disabled. Plate completion was **44**, **31**, and **31**, respectively. This measures a practical intervention on the learned policy under the existing protocol. It does not establish emergent language or identify why each receiver changed its behavior. Switching the route planner to BFS gave **41/48** full-team escapes, 46/48 plate completions and higher individual survival. This run has no clear advantage for risk routing on aggregate outcomes.

The fresh randomly initialized V3 policy escaped **0/16** games on the 9 × 9 survival rules with radio. The living teacher reached **18/24** full-team escapes on validation. Its strategy is scripted and its gameplay is labeled separately.

## C. Administrator

A neural Administrator completed PPO against the frozen 13 × 13 Runner checkpoint at 6,075 ticks. The Runner's parameters were checked for equality before and after the run. PPO used actual legal action masks, sampled rollout actions, sparse decision-time rewards, and the existing Administrator optimizer and value head.

| Opponent, same 32 test seeds | Games with team escape prevented | Average shifts |
| --- | ---: | ---: |
| Static | 14/32 | 0 |
| Random legal | 14/32 | 1.72 |
| Scripted delay | 13/32 | 0.94 |
| Neural Administrator, initial greedy policy | 14/32 | 0.03 |
| Neural Administrator, trained greedy policy | **14/32** | **0** |

The trained Administrator took no edits on these held-out maps and matched the static outcome. This is actual training with no demonstrated competitive advantage. Qualified historical self-play was **NOT RUN**.

## D. Replay library and cinematic exports

Use **Event focus** for spectator camera zoom and **Event pacing** for event-driven speed. Raw replay timing, trajectories, and events are unchanged. The 16:9 Cinema layout omits the research panels. The existing ground-level Follow view and Cognition View are still available.

| What to watch | Recording and moments |
| --- | --- |
| Untrained behavior | [Random-weight checkpoint](http://127.0.0.1:8765/workbench/index.html?replay=v3-untrained/first.json#arena) |
| Basic learned navigation | [9 × 9 escape](http://127.0.0.1:8765/workbench/index.html?replay=v3-small/success.json#arena) |
| Glade retreat, patrols, multiple nights, total escape | [17 × 17 escape, tick 34](http://127.0.0.1:8765/workbench/index.html?replay=v3-cinema-17/success.json&at=34&shot=director#arena), with patrol hits at 21, 27 and 33, shifts at 44 and 100, plates at 80, escape at 110 |
| Two plates | [13 × 13 plate completion, tick 15](http://127.0.0.1:8765/workbench/index.html?replay=v3-living/success.json&at=15&shot=director#arena) |
| Adaptation to an observed closure | [Nettle replans at tick 45](http://127.0.0.1:8765/workbench/index.html?replay=v3-replan-example/first.json&at=45&shot=director#arena) |
| Failed survival | [17 × 17 failure, tick 81](http://127.0.0.1:8765/workbench/index.html?replay=v3-cinema-17/failure.json&at=81&shot=director#arena) |
| Against the trained Administrator | [Runner win](http://127.0.0.1:8765/workbench/index.html?replay=v3-trained-admin/success.json#arena) · [Runner loss](http://127.0.0.1:8765/workbench/index.html?replay=v3-trained-admin/failure.json#arena). The Administrator makes no edits in either example. |

[Cinema screenshot](../artifacts/v3/cinema.png). Local H.264 exports verified at **1920 × 1080, 30 fps** are `artifacts/video/v3-cinematic.mp4` (14.63 s), `v3-pressure-plates.mp4` (3.50 s), and `v3-wall-shift.mp4` (3.43 s).

## E. Technical changes

The contextual policy has **23,655 parameters**. It combines embeddings of legal goal candidates using masked mean and max pooling, then conditions the goal, value and radio heads on this context and the Runner's state. The state includes daylight, health, impairment, mission progress, return-route distance, teammate sightings, previous goal, and freshness of received reports. Persistent memory is the Runner's own derived state. This pilot does not use a learned recurrent goal state.

Reachable goals are generated from recorded knowledge. Old relic and plate candidates become invalid when the team publicly completes those objectives, while remembered geometry is preserved. Programmed Dijkstra uses nonnegative distance, stale-cell and recent threat costs. These costs cannot access unseen patrols or tiles. The learned policy chooses the goal and can reconsider on a threat, delivered evidence, phase change, health change, obsolete objective, or blocked route. Sightings and intention announcements use the existing two-cell radio range, one-tick delivery and expiration. No receiver is forced to accept an assigned role.

Aggregated imitation retains up to 4,096 decision examples per group for search, exit, dusk/night, and plate situations. The teacher sees the same goal set and state as the learner. Only the learned network selects gameplay goals at evaluation. The separate RL pilot used one small on-policy update per batch of complete goal intervals, with discounted team returns and an auxiliary imitation loss. It is policy-gradient fine-tuning, not recurrent PPO, and produced no gain in team escapes.

## F. Training, verification and reproduction

All runs used PyTorch CPU and two threads. CUDA was unavailable in this environment. Wall times include each run's validation and checkpoint overhead and are not additive elapsed time because some jobs overlapped. Intermediate and final weights are retained locally.

| Run | Seed | Environment ticks | Episodes | Run time | Checkpoint used |
| --- | ---: | ---: | ---: | ---: | --- |
| Small survival, aggregated imitation | 71 | 49,357 | 2,688 | 200.16 s | `survival-71/ticks-6091.pt` (16/16 validation) |
| Living 13 × 13, aggregated imitation | 72 | 30,316 | 488 | 142.76 s | `living-72/ticks-30316.pt` (14/16 validation) |
| Small survival, policy gradient | 74 | 9,763 | 392 | 35.24 s | `survival-rl-74/last.pt` |
| Living 17 × 17, aggregated imitation | 75 | 24,553 | 208 | 113.54 s | `cinema-75/ticks-12088.pt` (13/16 validation) |
| Administrator PPO | 73 | 16,988 | 240 | 65.32 s | `admin-73/last.pt`, 547 legal decision opportunities |

Runner runs total **113,989 environment ticks**. The time bounds ended the first two runs before their requested tick limits. Headless experiments used separate training, validation, and test seed bands.

Verification: **47 tests passed**, **57 of 57** old and new replays reconstructed deterministically, and the production Workbench build and Edge browser smoke tests passed. Browser checks also verified V3 event deep links, camera, pacing, fullscreen and mobile layout. All three videos decoded successfully. The Runner wins and communication comparisons are from one training seed per stage. Audio, learned patrols, and a recurrent strategic policy were outside this pilot.

Example commands from the repository root:

```powershell
python -m maze.v3 train --seed 71 --ticks 100000 --seconds 200 --out artifacts/v3/survival-local
python -m maze.v3 evaluate --config configs/cognitive_pilot.json --checkpoint artifacts/v3/survival-local/best.pt --episodes 64 --out artifacts/evaluations/v3-local-small.json --replay artifacts/replays/v3-local-small
python -m maze.v3 train --config configs/v3_living.json --seed 72 --admin random --initial artifacts/v3/survival-local/best.pt --out artifacts/v3/living-local --ticks 50000 --seconds 140
python -m maze.v3 train-admin --config configs/v3_living.json --checkpoint artifacts/v3/living-local/best.pt --seed 73 --ticks 18000 --seconds 65 --out artifacts/v3/admin-local
python -m maze workbench
python scripts/export_video.py artifacts/replays/v3-cinema-17/success.json --out artifacts/video/v3-local.mp4 --director --ticks-per-second 9
```

## G. Next gameplay experiment

Give the Administrator explicit per-candidate geometry features from its existing global information: which observed approach would be interrupted and how the legal edit changes distance to the objectives. Then compare held-out prevention, edit use, and policy-gradient behavior against the same frozen Runner and the random and static baselines. The current converged greedy behavior provides a concrete baseline for that experiment.

