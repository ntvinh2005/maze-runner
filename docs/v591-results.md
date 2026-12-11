# Born to Learn · Experiment results

## Completed on-policy training

| Initialization | On-policy ticks | Active-agent transitions | Complete episodes | Full escapes | Optimizer updates | CPU wall time |
|---|---:|---:|---:|---:|---:|---:|
| Seed 591 | 50,960 | 196,772 | 200 | 147 | 710 | 1,461.4 s |
| Seed 592 | 12,264 | 48,598 | 48 | 36 | 175 | 654.4 s |

The primary run used eight workers and one optimizer pass per on-policy batch. It achieved 34.9 environment ticks per second wall clock, including rollouts, process overhead and updates, while calibration and regression jobs also used the machine. The smaller maps and workloads differ from the V5.9 pilot.

| Primary Stage A, sampled training | Full escapes | Key delivery |
|---|---:|---:|
| 17 Navigation | 46/50 | 50/50 |
| 17 Farming | 41/50 | 50/50 |
| 25 Navigation | 36/50 | 49/50 |
| 25 Farming | 24/50 | 44/50 |

There were 37 successful authentic state resets, accounting for 8,462 on-policy ticks and 26 full escapes. Reference prefix collection used another 2,031 simulator ticks, including prefixes that failed to produce a suitable reset. None entered the PPO update. The second initialization used eight successful resets and got six full-team escapes on those branches. Final evaluations start normally.

There were zero strategic delegations. The manifests record 302,560 primary-run sampled conditional head choices. Those include 167,474 no-message choices, 274 board-publish choices, 256 board-read choices and 11 packing choices. These counts measure intent. Replays record simulator execution separately. Calm Stage A worlds produced zero emergency evasion overrides. This does not measure evasion against creatures.

## Performance

| Fixed-action simulator tape | Headless ticks/s | With actor map and evidence recording ticks/s |
|---|---:|---:|
| 17 × 17 | 79.4 | 69.7 |
| 25 × 25 | 129.5 | 115.6 |
| 31 × 31 | 109.9 | 80.6 |

The two paths produced identical physical states and events. This diagnostic excludes policy inference and optimization. The [profile](../artifacts/v591/profile.json) and per-worker counters in the [training manifest](../artifacts/v591/actor.json) record different aspects of the cost. The [learning curve](../artifacts/v591/learning-curve.svg) separates normal-start escape rates from the overall sampled return.

No Stage B–D training or faction co-training ran. The Warden and Administrator remained frozen. A0 remains the official historical champion.

## Development checkpoint and transfer

| Deterministic development panel | Full escapes out of eight | Individual escapes |
|---|---:|---:|
| Warm-start initialization | 0 | 15 |
| 11,796 ticks | 0 | 17 |
| 25,791 ticks | 3 | 20 |
| 50,960 ticks | 1 | 18 |

The fixed development panel alone selected the 25,791-tick milestone for the Arena. Its score and the tie-break rule are saved in [selection.json](../artifacts/v591/selection.json). The 50,960-tick training checkpoint remains available for reproduction. Greedy development performance peaked earlier than sampled training performance.

| Sampled transfer of the selected checkpoint | Escape | End tick | Key sent to exit |
|---|---:|---:|---|
| 31 × 31, Farming | 5/5 | 315 | Yes |
| 41 × 41, Farming | 5/5 | 723 | Yes |
| 51 × 51, Farming | 0/5 | 1,560 | No |

These are separate single-seed experiments. At 51 × 51 all five survived, consumed 131 portions and failed to discover the key. Route and exploration coverage remain a substantial bottleneck at that scale. The 31 × 31 board-disabled branch still completed with five escapes at tick 325. It cannot identify a causal win benefit for the report.

In a separate [three-faction exhibition](http://127.0.0.1:8792/workbench/arena3d.html?replay=frozen-factions.json&camera=admin&reveal=mystery), Timed applied five legal wall swaps. Three Loyal inhabitants escaped and all five survived. The scripted Warden failed its strict joint objective. No league was trained.

Resume was checked by comparing a 30+30-tick restart with an uninterrupted 60-tick run. Actor and critic weights and both RNG states matched exactly. The development-selected model, complete latest milestone, optimizer states, board-control replays and manifests are preserved separately.


## Fresh matched outcomes

The sampled final panel used 64 pairs from ordinary starts with the same seed, layout, economy and decision temperature. It compares the initialized factorized policy with the 50,960-tick checkpoint.

| Scenario | Initialization full escape | Trained full escape | Individual escapes, before / after |
|---|---:|---:|---:|
| 17 Navigation | 15/16 | 15/16 | 79 / 79 |
| 17 Farming | 10/16 | 14/16 | 68 / 78 |
| 25 Navigation | 11/16 | 9/16 | 70 / 68 |
| 25 Farming | 10/16 | 8/16 | 60 / 58 |
| Total | 46/64 | 46/64 | 277 / 283 |

Eleven pairs improved and eleven regressed. The paired bootstrap 95% interval for full-escape change was −14.1 to +14.1 percentage points. Key deliveries were 61/64 and 62/64. Every inhabitant survived in both arms. The 128 matches ran in 505.4 seconds. The greedy subset tied at one full escape in eight per policy. The selected Arena milestone got 13/16 full escapes against 12/16 from initialization in the sampled subset. This small difference is insufficient for promotion over A0.

The [held-out before replay](http://127.0.0.1:8792/workbench/arena3d.html?replay=heldout-17-before.json&camera=director) and [after replay](http://127.0.0.1:8792/workbench/arena3d.html?replay=heldout-17-after.json&at=120&camera=director&inspect=1) use the same Farming seed. Two and five escaped, respectively. The trained match genuinely published a board report at tick 84 and unlocked the exit at tick 122. The selected scene illustrates a measured difference on this seed.

Robust food delivery, learned dawn coordination, causal social-memory gains and 51 × 51 competence remain open. Historical Guardian and recovery fixtures passed at 32/32 and 40/40. The Python suite passed 186 tests. Edge verified the Hunger-only HUD, a starving character recovering, the Dawn modal, the factorized inspector, historical playback and a real match generated and reconstructed from the selected Arena checkpoint. The production build passed.

## Evaluation commands

```powershell
python -m maze.v591_train --ticks 12000 --seconds 1600 --workers 4 --batch 4 --epochs 1 --seed 592 --out artifacts/v591/replica.pt
python -m maze.v591_review --arm h3 h4 --checkpoint artifacts/v591/actor.50000.pt --size 17 25 --preset navigation farming --panel test --count 16 --workers 8 --sample --out artifacts/v591/final-sampled.json
python -m maze.v591_review --arm h3 h4 --checkpoint artifacts/v591/actor.50000.pt --size 17 25 --preset navigation farming --panel test --count 2 --workers 4 --out artifacts/v591/final-greedy.json
python -m maze.v591_review --arm h4 --checkpoint artifacts/v591/actor.25000.pt --size 17 25 --preset navigation farming --panel test --count 4 --workers 4 --sample --out artifacts/v591/selected-25k-sampled.json
python -m maze.v591_review --arm h4 --checkpoint artifacts/v591/actor.25000.pt --size 31 41 51 --preset farming --panel dev --count 1 --workers 3 --sample --record --out artifacts/v591/transfer-dev.json
python -m maze.v591 --runner born-learned --checkpoint artifacts/v591/actor.25000.pt --size 31 --seed 72901200 --preset farming --sample --no-board --out artifacts/v591/recordings/board-off-31.json
python scripts/v591_select.py
python scripts/v591_curves.py
python scripts/check_v591_browser.py --learned born-17-after.json
```
