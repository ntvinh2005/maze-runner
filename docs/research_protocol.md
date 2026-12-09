# Research protocol

## Seed and selection policy

Training draws seeds below 100,000,000 from a deterministic run-seed/counter mapping. Validation uses 1,000,000,000 plus an offset, and test uses 2,000,000,000 plus an offset. Compare policies under the same seed block, map configuration, action sampling convention, and step budget. A training seed changes both policy initialization and its training layouts. A tournament cell stores its own episode list and summary. Missing cells are shown as unavailable.

The stage-1–3 validation gate defaults to a greedy 65% escape rate. The present navigation runs stayed below it, so the later neural runs were treated as engineering diagnostics. The 80K navigation run and its final checkpoint were designated before the held-out sampled evaluation. The 30K runs are short exploratory pilots and have different budgets. Their results are not a matched three-seed replication of 80K. No test seed result was used to choose the published checkpoint.

The balance grid uses 12 common validation maps per cell. The exploratory learned tournament uses 5 common validation maps per cell. Wilson 95% intervals describe binomial uncertainty within a cell. Common maps and shared checkpoints create dependencies between cells, so the intervals are not tests of differences between opponents. Longer runs should use equal budgets, independent training seeds and a prespecified paired analysis of evaluation outcomes.

## Stage gates and diagnoses

1. Require the reference policy to find real solutions and enforce protected terrain under adversarial edits.
2. Measure sampled and greedy navigation separately. Predeclare which action convention defines the progression gate before starting another training run.
3. Qualify the fixed-topology four-Runner relic task before adding the plates.
4. Measure whether plate activation exceeds appropriate local and random controls. Check waiting and pair participation across repeated controlled seeds.
5. Freeze a moderately successful Runner policy for Administrator training. Check the floor and ceiling of prevention rate before optimizing.
6. After both sides have baseline competence, compare latest-only and historical sampling at matched budgets. Select final checkpoints on validation and evaluate against separate test seeds.

Communication shuffling is a within-receiver sender-slot permutation. Recurrent-state resets and communication interventions can make observations or internal states out of distribution. Puzzle activation can occur by chance, so a successful single replay cannot establish intentional coordination. The learned example was selected for illustrating the observed puzzle event after the aggregate evaluation. It is not an extra independent positive trial.

## Counters

An environment tick is one simultaneous Runner movement step. Runner agent transitions count active Runners before each movement. Administrator decisions count decision windows including mandatory no-op windows. An update collects a full episode batch and performs one or more optimizer minibatch steps. A self-play generation is one Runner segment and one Administrator segment. Either segment can end early with the configured run budget.

