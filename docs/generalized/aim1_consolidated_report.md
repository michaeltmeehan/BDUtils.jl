# Aim 1 consolidated report

## Implementation

The analytical forward and backward filters, smoothing, population sampling
and continuous bridges cover the documented linear branching and genealogy
conventions. Cumulative inference supports overlapping windows, with
functional and derivative adjoints. Boundary and continuous path samplers
retain count constraints and lineage shifts.

Experimental divided differences and positive matrices provide alternative
backward representations. The matrix backend supports finite-state reports
and subcritical phase sampling. General overlapping matrix markers and
hybrid compression remain provisional.

Population-only unmarked binary demographic mechanisms can also be recorded
as exact events. Their analytical likelihoods and finite-state kernels are
documented in [analytical likelihoods](analytical_likelihoods.md).

## Validation

The [acceptance checklists](acceptance_checklists.md) record supported
domains and outstanding work. The [progress register](overnight_development_progress.md)
links focused tests, C2e comparisons, resource measurements and checkpoints.
The [research result register](research_result_validation.md) separates
computational evidence from mathematical and novelty review.

All seven C2e fixtures were compared with finite-state references. Seeded
bridge checks include rare callable birth and death rates. The aggregation
study compares endpoint laws, conditional information, score behaviour,
grid estimates, midpoint coverage and removal times. Its bounds concern
endpoint laws, not genealogy densities.

Independent complete-history calibration covers 400 pruned trees across two
regimes and 400 overlapping cumulative records with removing surveys. The
[calibration and compression status](../../validation/calibration-and-compression-20261216.status.txt)
records rank diagnostics, resource limits and the repeated presence benchmark.
The cumulative calibration uses the derivative backward route after the
forward expression exceeded its memory cap on some records.

An [independent equation comparison](aim1_literature_comparison.md)
matches the Manceau-style constant-rate likelihood and selected population
probabilities to numerical precision after aligning event conventions.
[Rare mixed bridges](../../validation/rare-mixed-bridges-20261216.log)
cover callable and piecewise rates with 40 paths per regime. The
[presence backend comparison](../../validation/presence-backend-comparison-20261216.log)
measures construction cost and rare-probability error for three
representations. A [higher-precision derivative run](../../validation/presence-derivative512-20261216.log)
checks the effect of cancellation.

Eight [cumulative backward stress cases](../../validation/cumulative-backward-stress-20261216.log)
cover overlapping counts, heterogeneous surveys and populations up to 24.
The largest log-likelihood discrepancy was 6.94e-9.

## Limits

Long observation schedules and overlapping cumulative windows exceeded
the measured resource caps. Expression graphs and positive matrix lifts
can grow rapidly. The stress results retain failures and reference cutoff
refinements. No uniform speed, stability or dimension advantage is established.
Larger mixed rare-endpoint studies and broader computational comparisons
remain open. The recorded-demographic extension excludes genealogy,
nonbinary events and continuous paths.

The [internal mathematical review](mathematical_review.md) records arguments
and conditions for R01–R39. Independent human proof review and broader
literature novelty assessment remain outstanding.

## Final verification

Archive `2ca4286` passed all 33,806 regression assertions. Precompilation,
package loading and the checkpoint diff check passed. See the
[final status](../../validation/final-verification-2ca4286-20261216.status.txt) and
[regression output](../../validation/full-regression-2ca4286-20261216.err.log).
The [scoped literature comparison](aim1_literature_comparison.md) identifies
related methods and the limits of the novelty assessment.
