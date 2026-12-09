# THE MAZE — Implementation and experiment report

## A. Implementation summary

Delivered a local procedural simulator, two trainable PyTorch policies, recurrent and sparse-decision PPO, constrained maze editing, three Runner and three Administrator baselines, held-out evaluation, historical checkpoint sampling, verifiable replays, a Canvas workbench, and H.264 MP4 export. The project lives in its own directory beside an existing unrelated project. The directory is outside any Git checkout, so branch, commit, and working-tree status are unavailable.

## B. Architecture

```mermaid
flowchart LR
    W[Seeded World Engine] --> R[Runner CNN and GRU]
    W --> A[Masked Administrator CNN]
    R --> W
    A --> W
    W --> O[Headless PPO rollouts]
    O --> C[Checkpoints and metrics]
    C --> E[Held-out evaluation and cross-play]
    E --> P[Replay reconstruction]
    P --> V[Arena and MP4]
    C --> L[Training Lab]
```

See [architecture and exact rules](architecture.md).

## C. Environment specification

The default world is 21 × 21, with four Runners, two relics, two distinct simultaneous plates, a protected central Glade, and four days of 128 ticks. All active Runners choose one of five moves and may share cells. Runner actors see a 7 × 7 crop, previous delivered messages when enabled, and public progress. They use neither global coordinates nor movement masks. Before day one and at night, the Administrator may no-op or exchange one open corridor for one wall, up to three successful edits. All proposed edits pass reachability and a time-bounded constructive cooperative witness. This guarantees existence of a fixed-board completion sequence after each certified edit. Future adversarial changes and limited-information actors remain empirical questions.

Collective escape yields +1, and timeout yields −1, with time-limited curriculum shaping when configured. Administrator terminal rewards have the opposite sign and successful edits cost 0.025. Escaping partially does not count as team success.

## D. Training results

All runs used CPU and two Torch threads. Wall time below is the logged training-loop duration and excludes post-run evaluation and imports. The smoke duration includes the recorded resume, with its initial training loop taking about two seconds.

| Run ID | Seed | Environment ticks | Episodes | Optimizer steps | Training time | Latest checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| navigation-smoke, resumed | 42 | 2,792 | 72 | 27 | about 2.5 s total | update-000009.pt |
| navigation-pilot-42 | 42 | 80,013 | 1,860 | 620 | 72.12 s | update-000155.pt |
| navigation-pilot-17 | 17 | 30,023 | 648 | 216 | 27.26 s | update-000054.pt |
| navigation-pilot-86 | 86 | 30,452 | 660 | 220 | 27.76 s | update-000055.pt |
| administrator-smoke | 42 | 2,456 | 120 | 45 | 6.93 s | update-000015.pt |
| selfplay-diagnostic | 42 | 1,728 | 24 | 18 | 2.96 s | update-000006.pt |

The 80K navigation pilot had 1.7% mean batch escape across its first ten updates and 33.3% across the last ten. Its final checkpoint escaped in 18/32 held-out test episodes when sampling actions, vs 2/32 for the random baseline on the same maps. The Wilson 95% intervals were 39.3–71.8% and 1.7–20.1%, respectively. The greedy **validation** results for the three pilots were 2/32, 0/32, and 0/32, so none cleared the 65% progression gate. The different action conventions and seed blocks make the sampled and greedy figures separate estimates.

The Administrator trained on 120 actual decisions vs 2,456 environment ticks. The self-play diagnostic performed six alternating updates with 6,912 active Runner transitions, 72 Administrator decisions, and historical opponents sampled twice. The team had 0/24 complete escapes during these rollouts. Per-update policy loss, value loss, entropy, approximate KL, clip fraction, gradient norm, explained variance, throughput, and counters are in each run's `metrics.jsonl`.

## E. Scientific evaluation

Each cell of the 21 × 21 validation balance grid uses the same 12 procedural seeds.

| Runner | Static Admin, escape / puzzle | Random legal Admin, escape / puzzle | Delay Admin, escape / puzzle |
| --- | --- | --- | --- |
| Random | 0/12 · 1/12 | 0/12 · 0/12 | 0/12 · 1/12 |
| Local heuristic | 0/12 · 3/12 | 0/12 · 3/12 | 0/12 · 1/12 |
| Privileged reference | 12/12 · 12/12 | 12/12 · 12/12 | 12/12 · 12/12 |

Mean successful times for the reference were 59.92, 60.42, and 63.92 ticks respectively. The interval for 12/12 is 75.8–100%, and for 0/12 is 0–24.2%. The reference demonstrates feasibility. The difference between its performance and the local heuristic shows the current gap in task difficulty.

On 24 matched 9 × 9 validation seeds, both the trained and random Administrators prevented 0/24 escapes against the reference. The trained policy averaged 0.417 edits vs 0.625 for random legal, and reference escape times averaged 20.92 vs 21.29 ticks. This supports neither increased prevention nor increased delay. The reference opponent saturates the task under this guard.

The 25-cell self-play diagnostic grid crosses the scripted controls and updates 2 and 6 using five maps per cell. The learned-versus-learned cells recorded 0/5 team escape across both checkpoints. The grid offers a pipeline check and does not demonstrate co-evolution.

| Matched 9 × 9 validation intervention | Complete escapes | Puzzle completions | Escaped Runner fraction |
| --- | ---: | ---: | ---: |
| Normal | 0/12 | 2/12 | 2.08% |
| Communication disabled | 0/12 | 3/12 | 6.25% |
| Communication shuffled | 0/12 | 3/12 | 6.25% |
| Recurrent state reset per tick | 0/12 | 3/12 | 2.08% |

These small diagnostic samples do not establish communication or memory benefit. Learned seed 1,000,000,004 is an illustrative selection from the normal condition. Two Runners activated the plates at tick 37, the second relic was collected at tick 40, one Runner escaped at tick 47, and the episode timed out at tick 72. No evidence establishes intent or specialization.

**NOT RUN** are the qualified four-Runner relic and puzzle training pilots, Administrator learning against a competent learned team, matched latest-only versus historical training, cross-size generalization of learned success, behavioral specialization analysis across repeated trials, and a qualified final test tournament. Unseen-seed navigation evaluation was run on the same map size.

## F. UI and visualization

Implemented Arena, embedded Agent Inspector, read-only Training Lab, replay comparison in Evolution Timeline, payoff tables and details in Tournament, and occupancy heatmaps and per-run evaluation in Observatory. The Arena supports smooth interpolated playback, event jumps, local crops, trails, selected sight overlay, playback speed, keyboard controls, cinema fullscreen, and PNG frame export. The replay schema identifies scripted and learned policies. No illustrative metrics were inserted.

The supplied scripted clip runs 8.5 seconds, and the learned diagnostic clip runs 11 seconds. Both are 1920 × 1080 H.264 videos at 30 fps. Desktop and mobile screenshots are in [artifacts/screenshots](../artifacts/screenshots/).

## G. Tests

The initial pytest invocation hit a Windows permission error in the shared temp directory. With a project-local `--basetemp`, all 25 tests passed. Tests exercise deterministic generation, reference feasibility across sizes, synchronization, lifecycle, information boundaries, rewards, candidate timing and masks, PPO gradients and ratios, frozen parameters, recurrent sequence equivalence, exact CPU resume, metrics, and replay tampering.

The Playwright Edge smoke suite exercised desktop and mobile layouts, replay controls, event jumps, agent selection, PNG downloads, fullscreen, both data views, tournament details, malformed artifacts and empty state. The static production build passed JavaScript syntax checks. All 14 recorded episodes reconstructed, and both clips decoded through FFmpeg.

## H. Hardware and performance

The machine has an Intel Core i7-12700H with 20 logical CPUs, 23.7 GiB detected physical RAM, and a GeForce RTX 3050 Ti Laptop GPU with 4 GiB VRAM. The installed PyTorch 2.12.0+cpu could not execute CUDA. The initial two-thread 21 × 21 CPU rollout benchmark measured 504 environment ticks/s and 2,016 active agent transitions/s over 4,096 ticks. End-of-run process RSS was 247 MiB, a point measurement. Peak host and GPU memory were unavailable. The default network sizes are 39,994 Runner parameters and 29,490 Administrator parameters. Retained checkpoints occupied about 19.5 MiB for the supplied runs.

Profiling the original rollout attributed 9.65 of 11.79 seconds to global observation and candidate validation, with 9.68 seconds cumulative inside breadth-first distance calculations. This motivated precomputing a walkability mask before BFS traversal. The optimized follow-up processed 1,924 ticks/s and 7,697 active agent transitions/s over 4,096 ticks, with 248 MiB of end-of-run RSS. This was one repeat under the same device and workload settings. Hardware benchmark rollouts include neural inference and legality checks. They omit optimization.

As an estimate based on the measured 80K training pilot, 100K navigation ticks would take about 90 seconds of training-loop time on this machine. Extrapolating that run to 500K gives about 7.5 minutes under the same conditions. Changes in environment size, decision frequency, success rate and optimization load change throughput.

## I. How to run

From the project directory, run `python -m maze workbench` and open `http://127.0.0.1:8765/#arena`. Run tests with `python -m pytest -q --basetemp .pytest-local`. The [README](../README.md) contains exact train, evaluate, resume, tournament, build and export commands.

## J. Limitations and blockers

The navigation gate failed under greedy execution. Cooperative success has not been reliably learned. The Administrator pilot used a privileged reference for pipeline validation and had no prevention signal on the evaluated maps. Time budgets and checkpoints are bounded at complete batch boundaries. Runner training uses a local recurrent critic. Candidate certificates are conservative. No Colab notebook, human-player mode, or live-training controls are provided. The standalone Workbench and CLI are local and require no cloud service.

## K. Next development steps

1. Diagnose the greedy and sampled navigation gap on the same held-out validation seeds. Inspect coverage, repeated actions, and goal proximity before changing budgets.
2. Retest the navigation gate with a predeclared action convention. Qualify a small fixed-topology team relic task before adding plate coordination.
3. Once a frozen learned team has a measurable range of success, measure Administrator prevention and cost against matched random legal and static controls. Use those checkpoints for a meaningful historical tournament.

## Follow-up survival curriculum

The 9 × 9 survival training task retains four Runners and lethal patrols. It simplifies the escape route to one relic and an exit, with no plate puzzle or wall shifts. Each Runner receives a dusk/dawn countdown. A scripted shelter reference escaped in 29/32 validation episodes, with a mean of 12.93 ticks among successful episodes.

The transferred navigation policy and both survival PPO checkpoints each escaped in 1/32 matched stochastic validation episodes. The survival PPO run used CPU, training seed 51, and 75,112 total environment ticks. The 27,315-tick checkpoint was also evaluated. The transferred checkpoint lost 104 of 128 Runner lives, and the final PPO checkpoint lost 108. Among active Runner appearances at dusk, 5/89 were sheltered before training and 1/116 after training. These counts are descriptive and provide no evidence that this PPO run learned to time a retreat.

A separate warm-start used 280 scripted shelter trajectories, yielding 12,063 active movement targets from local observations, and 12 supervised epochs. It escaped 13/32 validation episodes and 9/32 test episodes. PPO fine-tuning from those weights used seed 53 and 12,646 environment ticks. The final checkpoint escaped 7/32 validation episodes and 5/32 test episodes. This run did not improve on its demonstration initialization. The higher-performing replay comes from imitation, and its outcome does not establish that the network learned to use its clock to seek shelter.

### Structured radio and report memory

The structured-radio pilot used seed 54, an imitation checkpoint as initialization, and 18,845 PPO environment ticks across 27 updates. The same trained checkpoint escaped in 8/32 held-out episodes with the complete protocol, 7/32 with report memory reset each tick and fresh reports still present, and 7/32 with radio disabled. The recurrent state remained enabled in each condition. This small difference does not establish an advantage from persistent reports. The recorded learned episode at seed 2,000,000,000 shows Mica retaining a patrol sighting at tick 4 with no fresh message on that tick.

