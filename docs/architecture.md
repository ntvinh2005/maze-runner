# Architecture and rules

```mermaid
flowchart LR
  S[Seed and rules] --> W[Headless World Engine]
  W -->|7 by 7 crops and public state| R[Shared Runner CNN and GRU]
  W -->|Global map and masked candidate table| A[Administrator CNN and candidate scorer]
  R -->|Four independent action samples| W
  A -->|One sparse decision| W
  W --> T[Full episodes and GAE]
  T --> P[Recurrent PPO or sparse PPO]
  P --> C[Checkpoints and metric logs]
  C --> E[Held-out evaluation]
  W --> E
  E --> J[Versioned replays and reports]
  J --> U[Canvas Workbench and MP4 exporter]
  C --> U
```

## World

Default rules use a 21 × 21 grid, four Runners, four days of 128 ticks, two relics, two pressure plates, one locked threshold and one exit. The generator mixes randomized depth-first spanning mazes, extra connections, and denser room variation. The Glade is a protected 3 × 3 clearing with distinct permuted spawns. The gate is the exit's sole walkable neighbor. Generation uses deterministic rejection sampling if a map fails the structural check or the constructive witness exceeds the configured horizon.

Each Runner chooses stay, north, south, east, or west. Moves read the same topology and apply simultaneously in the sense that a Runner's movement cannot block another. Multiple Runners can occupy the same tile. After movement the engine collects shared relics once, checks simultaneous occupation of both distinct plates by active Runners, and processes escapes. The gate opens as soon as both objectives are complete. Escaped Runners become inactive. The final allowed tick can still produce a team win.

The Runner actor sees a radius-three square crop through walls, padded with walls at the map boundary. Local channels encode obstacles, Glade, gate, exit, relics, plates, teammates, self and terrain. Scalars expose time, public team progress, self-escape status, and optional received messages. No movement mask or global coordinates enter the actor. One shared CNN–GRU keeps one recurrent stream for each Runner in each environment. The critic uses that same permitted local representation. IDs are for the recording and actor inputs provide no explicit ID or role.

Signals are independent categorical actions with IDs 0–3. They arrive in the next observation. Slots follow cyclic relative sender order. The default delivery range is global when enabled. A nonnegative radius uses Manhattan distance between post-move positions. Disable overrides delivery with silence. Shuffle permutes the other sender slots per receiver and tick, preserving the received multiset. It does not affect an environment where a recipient has only one possible sender. Communication is off by default.

## Administrator

Before day one and after each nonterminal day boundary, the Administrator receives the global map, public progress and resource state, and an ordered array of candidate coordinates. Candidate 0 is always no-op. The other slots are enumerated deterministically from seed and tick, then filtered. Successful edits open one corridor wall and close one corridor cell, spend one budget unit and cost 0.025 reward by default. Closed cells cannot be occupied or protected. The boundaries, gate neighborhood, Glade, relic sites, plates and exit are protected. Invalid choices, if supplied externally, become no-op and are counted. Daytime movement has no intervening edits.

Connectivity verifies all unlocked-before-puzzle terrain forms one component and the exit is connected once the gate opens. The witness constructs serial shortest trips to remaining relics, sends a distinct pair to the plates in parallel, and routes the active team to the exit in parallel. A candidate needs a witness within the current remaining budget. If the unedited state fails this conservative certificate, only no-op is exposed. Witness failure is not a proof of impossibility. Validation at the current state supplies a fixed-topology plan. It gives no guarantee about a learned team under future edits it cannot anticipate.

## Optional corridor patrols

`patrols` defaults to zero. The patrol demo enables three deterministic creatures. They spawn away from the Glade, roam within five Manhattan cells of their individual spawn points, and take one orthogonal step every three movement ticks. They cannot enter the Glade, walls, gate or exit, and cannot occupy another creature's tile. The Administrator cannot close a cell a creature occupies.

A creature detects active Runners in the same row or column within five tiles of uninterrupted corridor. It approaches the nearest visible Runner when possible. After movement, it can stagger a Runner in the same or an adjacent corridor tile for the next two movement ticks. A one-tick break after a stagger prevents immediate reapplication. A stagger blocks movement only. It leaves inventory, escape status, signals, and plate occupancy intact. Creatures remain active during all movement ticks. No movement occurs during the Administrator's edit.

The existing observation tensor shape is preserved. In patrol episodes, channel 8 marks visible patrol cells with −1 in the 7 × 7 crop and channel 7 marks the centered Runner with −1 during stagger. The Administrator's global channel 8 marks patrol cells with −1. The feasibility witness checks geometry and the task in the absence of patrol delays. Patrol-enabled policies need separate evaluation. Existing checkpoints were trained under the ordinary rules.

The current survival demo enables unrestricted roaming through connected ordinary corridors. On each movement tick a patrol approaches the nearest visible Runner if it has a legal step that closes the distance. Otherwise, it randomly picks a free neighboring corridor, avoiding an immediate U-turn when an alternative exists. The random walk is seeded for replay, and the Glade, gate, exit, and walls still block patrols. Older recordings retain their original patrol territory.

Survival radio reaches active teammates at Manhattan distance two or less after movement. A signal chosen together with movement on tick T is delivered in the observation used to choose the move for tick T+1. Signals last one observation. Walls do not block this short-range radio. The scripted `local-radio` demonstration emits relic, patrol, and retreat-time signals from the sender's own observation. Learned signals still use unassigned IDs, and previous survival checkpoints were not trained with radio on.

The optional structured radio in `configs/survival_memory.json` gives codes 1–3 fixed meanings: relic sighting, patrol sighting, and retreat. A sender chooses what to report. Reports about relics and patrols are sent only when they are in that sender's existing local crop. The packet carries the nearest such sighting and its observation tick. Receivers retain the latest report per sender and category for up to 12 ticks, including after leaving radio range. A sighting remembers a position as observed then and does not track later movement. The actor receives a decaying signal and a separate spatial marker when the reported position fits its crop. The GRU continues to maintain its own recurrent state. Disabling communication clears both incoming packets and report memory.

## Optional survival schedule

The survival demo has eight cycles of 56 ticks, split into 38 daylight ticks and 18 night ticks. One patrol persists day and night. At dusk, up to six additional patrols spawn in unoccupied corridors at least two tiles from an active Runner. The additional patrols disappear at dawn. In this preset all patrols move every two ticks and see up to six corridor tiles. Administrator decisions occur before the first day and at each dusk, with the same three-edit cap.

Runners start with two health and lose one per attack. The first hit staggers movement, and the second eliminates the Runner for the rest of the run. Glade remains safe at all hours. Returning before dusk is a survival choice. The simulator does not send anyone back automatically. Surviving Runners can continue after a loss until they escape, are eliminated, or run out of time. Full team success still requires all four to escape. The maze editor's witness checks the geometry and objectives without simulating future encounters.

Runner observations include a signed phase countdown normalized by the length of one cycle. A positive value gives time until dusk. A negative value gives time until dawn. The existing episode time-remaining feature still gives the total horizon. Standard episodes retain their original feature layout and time convention. The clock indicates urgency without revealing a path to the Glade.

The small survival curriculum uses a 9 × 9 layout, four Runners, one relic, no plate puzzle, and three cycles of 32 daylight and 10 night ticks. It uses one daylight patrol, up to two additional night patrols, and a static topology. Its shaping includes progress toward the active objective, a bonus for the fraction of the original team sheltered at dusk, and a penalty for each health point lost. Evaluation still counts a win only if the entire team escapes.

## Rewards and optimization

Success is +1 to the Runner team and −1 to the Administrator, with signs reversed on timeout. The Administrator also pays the edit cost. Its transition reward aggregates costs and terminal reward between real decision opportunities, discounted per decision with gamma 0.99. Runner discount defaults to 0.995 per tick.

Training curricula can add `scale × (gamma × Phi(next) - Phi(current))` with zero terminal potential. Navigation uses mean reciprocal shortest-path progress. Team tasks use 0.25 per acquired relic, 0.35 for a latched plate puzzle, and 0.6 times the escaped fraction. This privileged reward calculation stays in the simulator. Evaluation reports actual escapes separately from shaped return.

The collector batches headless policy inference across active episodes. Complete episodes supply finite-horizon GAE targets. Contiguous length-32 Runner sequence chunks carry their rollout-start hidden state, replay the GRU during optimization, and mask padding and post-escape actor samples. Administrator PPO stores the original map, features, and legal mask only at decision ticks. Clipped ratios, entropy, value loss, advantage normalization and gradient clipping are applied over the corresponding valid samples. Alternating self-play freezes one faction per segment and can choose a retained historical or scripted opponent.

Full-episode batch boundaries are the checkpoint and time-limit boundaries. A run can overshoot a soft tick or time budget by its final batch. Checkpoints preserve weights, both optimizers, RNG states, counts, configuration, source fingerprint and available history. Exact replay of training after a resume assumes matching numerical execution and intact historical checkpoints. Training has no mid-rollout resume. Replays independently record exact actions, state snapshots, edit deltas, rewards and events for verified reconstruction.

