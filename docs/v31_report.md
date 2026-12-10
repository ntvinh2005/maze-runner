# THE MAZE V3.1 — The Administrator Awakens

V3 baseline `f1c4b11`. The permanent opponent is the V3 living checkpoint at 30,316 ticks, SHA-256 `9a05dd24f1fee7d9fa9305a5f733be50cf979f49bc245f3c6b60936040e5e5a1`. The Runner's weights, strategy, memory, planner, and radio were kept fixed. Only the recorded metadata for an observed blocked route was extended. Runner equality is checked before and after each experiment.

## A. The old policy chose no-op because its scores were nearly tied

We restarted the original 240-episode Administrator run from its saved initialization, using the historical frozen 6,075-tick Runner. It reproduced the final weights bit for bit. In 547 decisions, 429 had all 17 actions legal (no-op and 16 edits) and 118 had only no-op. It sampled **398 edits** and chose **149 no-ops**, including 31 when an edit was available. There were **66 actual PPO minibatch updates**, 16,988 simulator ticks, a summed terminal reward of −96, and 9.95 in edit costs.

On 32 development scenarios against the strongest frozen Runner, the old policy made **0/63 eligible edits** when greedy and **53/56** when sampled. Among eligible states, greedy evaluation assigned no-op **6.36%** probability on average. Uniform across 17 actions would be 5.88%. Mean entropy was 2.8328 nats, almost the maximum of ln(17) = 2.8332. A small score difference picked no-op every time.

| Training decisions | Count | Mean return | Mean GAE advantage |
| --- | ---: | ---: | ---: |
| All no-ops | 149 | +0.616 | +0.720 |
| No-op, edit available | 31 | −0.392 | −0.173 |
| Edits | 398 | −0.413 | −0.238 |

Forced no-op states distort the unstratified comparison. Once limited to decisions with alternatives, the mean return difference was about the size of the 0.025 edit cost. These on-policy distributions describe the sampled states and actions. The legacy candidate features provided coordinates, progress, and a pooled global view. The evidence supports near-uniform discrimination and a small no-op preference. The relative influence of cost, features, and learning budget remains uncertain. [Exact audit, distributions and per-decision probabilities](../artifacts/v31/legacy-audit-exact.json).

## B. The legal action space had useful edits, unevenly distributed

At each sampled decision, the probe copied the actual world and episode-local Runner state, including memory, active goals, inboxes, and NumPy RNG, while sharing only the frozen neural weights. It branched no-op and a bounded set of legal edits, then used a static continuation in each branch. Seeded patrol behavior and the continuation rule were shared. Outcomes include full escape, time, individual escapes, eliminations, relics, puzzle, and actual cost. This diagnostic used development seeds only. The policy has no access to the copied Runner state or branch outcomes at inference.

| Development probe | Legal sampled states | States with a profitable edit | Branches including no-op |
| --- | ---: | ---: | ---: |
| Original 13 × 13 | 19 | 1 | 133 |
| Existing 17 × 17 cinematic rules | 23 | 6 | 161 |
| Experimental 13 × 13 with windows every eight ticks | 35 | 7 | 245 |

The separate 13 × 13 configuration adds opportunities, with the same two-edit budget, cost, objectives and structural witness. The primary held-out comparison uses the existing 17 × 17 rules. In that probe, all six profitable states occurred at tick zero. Later interventions were found on the experimental schedule. Every edit still goes through the existing occupancy, connectivity and mission-feasibility checks.

## C. Features and training

A contextual network with 13,874 parameters pools the legal candidate set and estimates relative value for each edit. Its 41 features describe the current world and candidate, including mission timing, budget, cost, changes in geometric routes to each objective class, the Glade and exit, how many active Runners might use the affected route, and proximity to Runners, patrols and plates. No-op has relative value zero. The threshold for taking an edit was selected by cost-adjusted return on development episodes. Candidate geometry also serves as a separately labeled scripted control.

The imitation model trained on aggregated learner-visited decision states with measured counterfactual deltas as targets. Branches were counted separately from actual rollout decisions. The existing 17 × 17 run collected **209 decisions**, **72 labeled states**, and **432 branches** in 230 s. Its selected checkpoint was taken after **173 decisions** and prevented 5/16 validation escapes at a net return of −0.378 per episode. The experimental 13 × 13 imitation run reached **652 decisions**, **100 labeled states** and **500 branches**. Its selected policy stayed at the static validation outcome.

The 17 × 17 PPO refinement used fresh on-policy trajectories and the original terminal and edit-cost objective. It ran for **2,015 decisions**, including **1,792** with a legal edit, **1,272** edits, **86,267 environment ticks**, **672 episodes**, and **200 optimizer updates** in 198.45 seconds through the final optimizer batch. Its last checkpoint prevented **3/16** validation escapes, with −0.639 return per episode. The imitation checkpoint remained the preselected finalist. The last PPO checkpoint gets a descriptive test comparison.

On 12 separate paired development maps, the privileged counterfactual reference prevented **9/12** escapes at mean net return **+0.494**. The geometry heuristic prevented **7/12** at **+0.119**. Static, random legal, legacy greedy, scripted delay, and imitation each prevented **6/12**. This diagnostic benchmark measures a restricted lookahead reference and was kept out of final testing. [Paired development results](../artifacts/v31/development-paired-17.json).

## D. Held-out result

All seven arms played the same 128 fresh scenarios on the existing 17 × 17 configuration. The mean escape time in this table uses only full-team successes. Survival includes every Runner that was alive at episode end, including those who escaped.

| Administrator | Prevented | Individual escaped | Survival | Mean edits | Mean cost | Net return | Success ticks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Static | 42/128 (32.8%) | 83.4% | 88.9% | 0.00 | 0.0000 | −0.344 | 99.74 |
| Random legal | 42/128 (32.8%) | 81.8% | 88.3% | 2.41 | 0.0604 | −0.404 | 105.59 |
| Legacy V3 PPO, greedy | 42/128 (32.8%) | 83.4% | 88.9% | 0.00 | 0.0000 | −0.344 | 99.74 |
| Geometry heuristic | 55/128 (43.0%) | 76.6% | 86.9% | 1.84 | 0.0459 | −0.187 | 104.18 |
| Scripted delay | 62/128 (48.4%) | 71.7% | 82.2% | 1.67 | 0.0418 | −0.073 | 103.53 |
| Imitation, selected on validation | 44/128 (34.4%) | 82.2% | 89.5% | 0.13 | 0.0033 | −0.316 | 99.99 |
| Imitation + PPO, descriptive | 48/128 (37.5%) | 80.5% | 89.1% | 0.62 | 0.0154 | −0.265 | 103.63 |

The selected model made **17 edits in 363 eligible decisions**. It improved prevention by **1.56 percentage points** against each primary baseline, with 95% paired bootstrap intervals of **−1.56 to +4.69 pp** against static and **−7.03 to +10.16 pp** against random. The discordant prevention counts were **3 vs 1** against static and **16 vs 14** against random. The net-return gaps were **+0.028** [−0.034, +0.090] and **+0.088** [−0.084, +0.259] respectively. For cases where both teams escaped, the paired delays were 0.55 ticks against static and 0.73 against random. Against scripted delay, the selected model was **14.06 pp worse** [−22.66, −5.47]. PPO made 79 edits in 389 eligible decisions and gained **4.69 pp** against each primary baseline, with both paired intervals spanning zero. All arms had zero invalid edits. [Raw held-out metrics, seeds and uncertainty](../artifacts/v31/held-out-17.json).

## E–F. Gameplay and footage

The [matched static replay](http://127.0.0.1:8765/workbench/index.html?replay=v31-oracle-intercept/static.json&at=66#arena) and [edited replay](http://127.0.0.1:8765/workbench/index.html?replay=v31-oracle-intercept/counterfactual.json&at=24&shot=director#arena) share development seed **1,000,003,908** on the experimental schedule. With no edit, the team opens the passage at tick **66** and all four escape at **85**. With one privileged counterfactual edit at **24**, Ember and Nettle independently observe the obstruction and replan at **34**. The team opens the passage at **185** but nobody escapes by **192**. The edit costs 0.025. This is a real edit effect in a matched simulation, selected using the privileged reference.

The existing [17 × 17 Runner recovery](http://127.0.0.1:8765/workbench/index.html?replay=v3-replan-example/first.json&at=44&shot=director#arena) shows the team escaping at tick **60** after Nettle replans at **45**. Its Administrator used random legal edits. The new Arena follows the closing wall and draws a dashed tether from each highlighted Runner to its recorded obstruction when present. Older recordings retain their existing behavior.

On held-out seed **2,000,031,098**, the [learned Administrator](http://127.0.0.1:8765/workbench/index.html?replay=v31-learned-matched/prevented-imitation.json&at=100&shot=director#arena) edits at ticks **0** and **100**. Two Runners escape before timeout at **280**, compared with [all four escaping at 136](http://127.0.0.1:8765/workbench/index.html?replay=v31-learned-matched/prevented-static.json&at=128#arena) on the same static seed. On seed **2,000,031,044**, [all four escape at 188 after a learned edit at 100](http://127.0.0.1:8765/workbench/index.html?replay=v31-learned-matched/adapted-imitation.json&at=100&shot=director#arena), versus [164 with no edit](http://127.0.0.1:8765/workbench/index.html?replay=v31-learned-matched/adapted-static.json&at=148#arena). The obstruction-to-replan sequence above comes from the privileged diagnostic. These paired held-out recordings were selected as examples after scoring every scenario.

The local H.264 clips are **1920 × 1080 at 30 fps**. In `artifacts/video/v31-route-blocked.mp4`, the privileged edit starts at **0:00.93** and the blocked-route event at **0:02.57**. In `artifacts/video/v31-static-escape.mp4`, the passage opens at **0:00.80**, and the full-team escape appears at **0:03.43**. In `artifacts/video/v31-learned-prevention.mp4`, watch for the second shift at **0:03.97**, two individual escapes by **0:04.63**, and timeout at **0:09.23**. In `artifacts/video/v31-learned-escape.mp4`, the shift appears at **0:01.07** and the team escapes at **0:06.60**. [Recorded obstruction screenshot](../artifacts/v31/route-blocked.png).

## G–H. Qualification and verification

The learned Administrator missed the 10-point qualification gate. Historical self-play therefore remains **NOT RUN**. The largest unresolved question is whether training directly against the strong delay heuristic's action labels adds enough useful examples to improve decisions on new maps. The probes sampled a limited set of moves and used static continuation, so their measured gains do not bound the best multi-edit strategy.

Tests cover exact continuation against an independently produced no-op trajectory, source state isolation, legal encoding and masking, retained solvability, the optional schedule, and paired cost accounting. All 51 Python tests passed, the Workbench built and passed browser smoke checks, and 63 replay files reconstructed successfully. Training ran on an Intel i7-12700H with CPU-only PyTorch. The historical Runner stayed frozen. Selected imitation weights are in `artifacts/v31/imitation-17/best.pt`, and the descriptive PPO weights are in `artifacts/v31/ppo-17/last.pt`. Weights and MP4s are stored locally. The report data and raw replay inputs are versioned.

### Reproduction

From the repository root:

```powershell
python -m maze.admin_audit --out artifacts/v31/audit-local.json
python -m maze.admin31 probe --config configs/v3_cinema_17.json --episodes 24 --candidates 6 --out artifacts/v31/probe-local.json
python -m maze.admin31 imitation --config configs/v3_cinema_17.json --seed 81 --decisions 2000 --seconds 230 --forks 120 --candidates 5 --validation 16 --out artifacts/v31/imitation-local
python -m maze.admin31 ppo --config configs/v3_cinema_17.json --initial artifacts/v31/imitation-local/best.pt --seed 83 --decisions 2000 --seconds 205 --workers 4 --validation 16 --out artifacts/v31/ppo-local
python -m maze.admin31 evaluate --config configs/v3_cinema_17.json --initial artifacts/v31/imitation-local/best.pt --refined artifacts/v31/ppo-local/last.pt --episodes 128 --workers 7 --out artifacts/v31/test-local.json --replay artifacts/replays/v31-local-matched
python -m maze workbench
python scripts/export_video.py artifacts/replays/v31-oracle-intercept/counterfactual.json --out artifacts/video/v31-local.mp4 --director --start-tick 21 --end-tick 40 --ticks-per-second 7
```

Wall-clock cutoffs can change the final iteration count across machines. Development band 1,000,003,400 is used to select cutoff and checkpoints. Probe states start at 1,000,003,900. Final evaluation starts at **2,000,031,000**, separate from prior tests, validation, and all training.

