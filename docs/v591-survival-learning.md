# V5.9.1 survival learning continuation

## Arena reference

The [corrected executor](http://127.0.0.1:8793/workbench/arena3d.html?replay=survival-tactics-corrected.json&at=117&runner=3&camera=follow&inspect=1) and [historical executor](http://127.0.0.1:8793/workbench/arena3d.html?replay=survival-tactics-classic.json&at=117&runner=3&camera=follow&inspect=1) share the same 25 × 25 Light seed and frozen 253,215-tick actor. The first different movement is recorded at tick 118 while Nettle still aims for the same cell. Ember opens the exit and escapes at tick 214 in the corrected arm. The historical arm ends with zero escapes. Both finish with one survivor. This is a selected programmed-execution comparison.

## Baseline and observations

The immutable reference is commit `5ee51dceba2c28be6d63b2d3cdc99ce5983d6b60`. The previous checkpoint, best Arena checkpoint, training manifests, replay files and 32-layout panel are retained. The continuation has its own directory. Checkpoint hashes and all development seed identities are in `artifacts/v591/survival-learning/design-published.json`.

The baseline audit reproduced zero full escapes on all eight Light layouts for frozen C2, initialization, 100K and 250K. The sampled 250K checkpoint recorded four escapes, 30 deaths, 68 hits and three unlocks. C2 recorded six escapes, 20 deaths, 50 hits and three unlocks. The 95 normal-start Stage B Light episodes produced one full escape and 324 deaths.

Normal starts offered 15,525 legal packing agent-ticks and five legal transfer agent-ticks. Nine packs and zero transfers executed. Mean assigned probability in those legal opportunities was about 0.069% for pack and 0.134% for transfer. Of 17 requested assistance resets, one reached assistance and 16 reached carrying only. The audit retains the raw exposure and policy mass. It also records twelve-tick death windows from the archived 31 × 31 Light demonstration. Nettle had two hits 101 ticks apart. Fen had three hits, the last two 12 ticks apart. These are examples with different encounter patterns.

In the archived 250K demonstration, Nettle announced a joint expedition and Sable accepted. Nettle selected Board then Plant, and Sable selected Board while the engine registered completion. Treat this as incidental completion. Sable's six pantry packets were eaten immediately at the pantry.

## Experimental execution

- **Tactics** uses the timed navigation walk mask to enforce present starvation stride and stagger. It limits future walking and sprinting with a conservative satiety bound. Observed nocturnal tracks expire across dawn. Visible nearby danger can allow the tactical search to reconsider eating or unlocking, with starvation eating retained. The historical planner remains available. The forecast uses remembered local geometry and observed creatures, with no future spawn coordinates, no path through unknown space, and no forecast of new climbing or new restraints beyond the initial candidate. The beam remains four ticks in the active comparison.
- **Commitments** expose separately selectable, reachable accepted-task goals with an exact local task ID, peer, target, remaining time, route duration and hunger estimate. Selecting a task uses the legal navigation controller. Acceptance alone leaves the destination unchanged. Speech and tools condition on the currently selected task features while remaining independent. A new threat, damage, severe hunger or approaching sunset can reopen the commitment decision. The actor remains factorized and retains its pretrained weight shapes. The candidate interpretation is versioned as observation schema 2.
- **Measurements** distinguish selected task goals and their movement from ordinary task completion. The on-policy manifest records legal, selected, issued and executed interactions, scheduled and reached reset family, prefix effort and joint movement by task ID. It only counts matching task goals at the same tick as joint selection.
- **Opportunity resets** independently shuffle map/difficulty and requested family in blocks of 24, with six Farming anchors and six reset requests per block. A bounded reference prefix can collect a legal ration in the assistance branch. The actual state, history and RNG are inherited. Failed searches continue from normal spawn and keep their failure and prefix costs. Temperature 1.55 applies to the legal tool menu for at most the first 48 continuation ticks of actual pantry and assistance opportunities. The optimizer reconstructs head probabilities using the behavior temperature stored in each sample.
- **Critic** compares the inherited 14-feature value model against a compact training-only shared per-Runner encoder. It uses 21 global features and five masked 24-feature inhabitant records, with mean and max pooling. It represents custody, carrier distance, shelter and exit distance, nearby creature pressure, health, satiety, objectives and team dispersion. The rich branch preserves actor Adam state and starts a new critic and new critic Adam state. Neither actor inputs nor team rewards use the critic's privileged features.
- **Credit** retains the shared escape-only reward and shared GAE for on-policy learning. The separate controlled branch audit compares one stationary legal tool with no tool, holding the initial teammates' actions and RNG streams fixed. The tail is autonomous and frozen. No counterfactual label changes PPO. Values at 12, 32, 64 and 96 ticks are partial discounted returns unless the branch ends naturally. The tested donation preserved the donor's life through the 96-tick window in one branch. Neither branch opened the exit. In a separate packing comparison the branch that packed ended with five escaped at +85, while the no-tool branch had three escaped at +96 and remained nonterminal. Neither result establishes a general benefit or a learned strategy.
- **GAE** retains gamma .999 and lambda .99 for the first controlled critic comparison. Each batch measures target variance at lambda .99, .995 and .999 against the same value snapshot. These are diagnostics, not three trained arms. In the first rich-critic smoke batch the corresponding variances were 13.82, 21.06 and 41.00. A higher-lambda optimization arm is conditional on its observed learning signal.
- **Curriculum** explicitly separates Single, Day Threat and Limited Night from the official Light and Strong-night presets. The first learning arms use 17/25/31 Single with Farming anchors. Wider threat progression and 500K continuation depend on observed development performance. The 750K and 1M extensions depend on progress against the earlier selected checkpoint. The 64 fresh qualification layouts are reserved for a candidate that passes development gates. A0 is not automatically promoted or replaced.

## Bounded run and reproduction

Run from the repository root. The detached overnight process uses the command below and writes its PID, stdout and stderr under `artifacts/v591/survival-learning`. Eight workers were chosen for the local 20-logical-CPU host based on the earlier working eight-worker Stage B and the short migration smoke. The parent is never written. Every completed batch atomically saves the current actor, critic, optimizer, RNGs, curriculum identity and ancestry counters. Three recovery slots rotate. Setting the stop file requests a safe-boundary stop. Run the same command after the writer has exited to resume the separate experiment. Use the remaining desired seconds for a resumed run.

```powershell
python -u -m maze.v591_overnight --seconds 28800 --workers 8 --batch 8 --pilot 18000 --target 500000 --max-target 1000000
python -m scripts.v591_survival_baseline
python -m scripts.v591_credit_diagnostic --family assistance --out artifacts/v591/survival-learning/credit-diagnostic-published.json
python -m scripts.v591_credit_diagnostic --family pantry --out artifacts/v591/survival-learning/packing-credit-published.json
python -m scripts.v591_survival_progress
python -m pytest -q --basetemp .pytest-v591-survival-learning
python scripts/build_workbench.py --out dist
```

The initial rich-critic smoke completed 595 additional ticks and six optimizer updates in an isolated path. Exact resume then added 672 ticks and 12 updates from that saved rich critic and optimizer, including a valid deadline-truncated segment. Both checks are excluded from overnight ancestry. Python regression verification covered 191 existing tests and nine targeted tests, including four new survival tests. The static Workbench build, deterministic reconstruction and Arena loading of both tactical replays passed.


## Frozen tactical panel

Each arm ran eight matched diagnostic layouts across Single and official Light. The calibrated Hunger executor was retained for physical consistency. It produced mixed mission results.

| Frozen actor | Escapes old / corrected | Deaths old / corrected | Unlocks old / corrected | Full escapes old / corrected |
| --- | ---: | ---: | ---: | ---: |
| A0/C2 | 16 / 18 | 10 / 9 | 7 / 8 | 1 / 1 |
| 100K | 15 / 13 | 21 / 23 | 5 / 5 | 0 / 0 |
| 250K | 13 / 14 | 16 / 17 | 5 / 6 | 0 / 0 |

The ranking leaves all three historical actor checkpoints untouched. The confirmed resumption and live learning results are reported separately from these frozen comparisons.

## Verified overnight start

The first live aggregate-critic batch inherited the 253,215-tick actor, critic, optimizer and RNGs. It saved at 256,449 ticks and 3,276 cumulative updates, adding 3,234 on-policy ticks and 41 updates at 31.4 ticks/s. Three of eight episodes reached full escape, all in Farming. The Single creature episodes added successful key deliveries, with no full escape in this batch. These are training outcomes. No candidate was selected or evaluated at this point.

`aggregate-start-published.pt` and its hash manifest capture this first batch independently of the live `aggregate.pt` writer. `frozen-development-published.json` contains the 32 completed evaluation runs of the 253K initialization under the selected tactical and observation conditions. It remains separate from actor training outcomes.

## Overnight outcome

The overnight process completed its midpoint evaluation and exited without error. The selected run stopped at 375,139 cumulative ticks and 4,652 optimizer updates. Its ancestry added 121,924 on-policy ticks and 1,417 updates from the 253,215-tick parent in 57 minutes of trainer time. The rich-critic comparison used another 20,249 ticks on its own branch. Total elapsed time including the frozen comparisons and development evaluations was approximately 87 minutes.

On the 12 matched Single and Light development layouts, sampled execution gave these outcomes.

| Checkpoint | Full escapes | Individual escapes | Deaths | Key deliveries |
| --- | ---: | ---: | ---: | ---: |
| Frozen 253,215 | 0 | 15 | 27 | 5 |
| Aggregate critic, 273,537 | 0 | 24 | 26 | 7 |
| Rich critic, 273,464 | 0 | 16 | 31 | 6 |
| Aggregate continuation, 375,139 | 0 | 17 | 34 | 7 |

The selected aggregate pilot improved individual escapes mainly in Single. The 375K continuation lost much of that gain. On the four official Light development layouts, the sampled 375K policy recorded one individual escape and one key delivery, with 16 deaths out of 20 inhabitants. No evaluated arm completed a full-team Light escape. The continuation gate closed, leaving the 500K stage and the fresh final qualification panel unused. A0 remains champion.

The 272 continuation training episodes after the aggregate pilot contained two food transfers and two task IDs with movement while both participants selected the same task. None of the sampled or greedy development arms transferred food. This is training evidence of action occurrence. The study did not establish useful cooperation across layouts. All 19 newly requested assistance resets across the pilot arms and continuation failed to reach the stricter condition, so assistance coverage remained a bottleneck.

The three saved states are `aggregate.pt`, `rich.pt` and `selected.pt` under `artifacts/v591/survival-learning/`. The final manifests, per-layout development outputs, gate result and cohort curves are saved with the `-published` suffix. The three checkpoint file hashes were verified against their manifests. The aggregate pilot remains the best measured experimental survival checkpoint in this run.

### Matched Single-creature replay

Development seed 161594027 uses the same 25 × 25 Single rules, selected tactical executor, accepted-task observations and sampled execution for both recordings. The frozen 253K actor repeatedly regains the key and ends with zero escapes and three survivors. The 273,537-tick aggregate pilot opens the door at tick 296 and finishes with four escapes and four survivors. The policy recorded no explicit joint-task movement on this seed. This is a selected mission improvement, with no claim of a cooperation mechanism or a result on the official Light preset. Both files were reconstructed and loaded in the Arena at tick 290.

- `artifacts/v591/recordings/survival-single-pilot-273k.json`
- `artifacts/v591/recordings/survival-single-baseline-273k.json`

To reproduce, call `maze.v591.match` with seed 161594027, `survival_rules(25,"single")`, sampling enabled and the `experiment` settings from `aggregate.pt` in both arms. Use `stage-b.250000.pt` for the frozen actor and `aggregate.pt` for the learned actor. Set `discovery_log=True` when recording for the Arena.
