# Research result validation status

This register distinguishes implementation and computational checks from
personal mathematical verification and literature novelty. The latter two
remain open for the draft results. The source specifications and their
assumptions remain the reference; numerical agreement is not a proof.

The [internal mathematical review](mathematical_review.md) records the
arguments and their conditions for R01–R39. It does not constitute independent
human verification.

| Results | Computational status | Evidence and limits |
| --- | --- | --- |
| R01–R05 | Implemented and checked | Classical and generalized transition laws, composition and marked coefficients; see [verification register](verification_register.md). |
| R06–R08 | Implemented and checked | Scheduled, exact occurrence and composed likelihood operators; finite-state and direct enumeration tests. |
| R09–R12 | Implemented in documented genealogy convention | Reconstructed lineage probabilities, compatible intervals and point updates; C2e fixtures and genealogy tests. |
| R13–R15 | Implemented | Positive forward expressions, signed derivative backward messages, functional and derivative cumulative adjoints and smoothing; finite-state and C2e comparisons. |
| R16–R17 | Implemented in supported domains | Both population sampling directions and continuous bridges, with scheduled, occurrence, genealogy and cumulative paths. [Rare mixed bridges](../../validation/rare-mixed-bridges-20261216.log) cover callable and piecewise rates. Larger joint-law studies remain open. |
| R18 | Validated in measured domains | Seven C2e fixtures, independent history calibration, rare mixed bridges and capped stress matrices. Long schedules exceeded memory or time limits; see [acceptance checklists](acceptance_checklists.md). |
| R19–R21 | Derived, with computational examples | Exact rational Hankel ranks check static presence lower bounds; derivative cancellation and representation growth are measured. R21's impossibility statement requires mathematical review. |
| R22–R25 | Experimental implementation | [Divided differences](positive_divided_differences.md) cover positive point and marked operators, smoothing and population sampling. Known survey removals and thresholds are excluded. |
| R26–R28 | Implemented for the stated constant-rate comparison | [Aggregation study](temporal_aggregation.md) and [recovery results](../../validation/aggregation-recovery-20261216.status.txt) cover moments, bounds, information, scores, grid fits, midpoint coverage and removal times. Endpoint bounds do not apply to tree densities. |
| R29–R33 | Experimental implementation | [Matrix realizations](positive_matrix_realizations.md) cover Toeplitz lifts, intervals, points, thresholds and finite-state reporting. General overlapping matrix markers remain provisional. |
| R34–R36 | Experimental implementation | Riccati ODE comparison, Kronecker pairing and phase sampling under a subcritical product. Dense matrices and forward conversion can be expensive. |
| R37 | Computational examples and recorded derivation | Exact rational Hankel ranks and presence growth benchmarks. No universal bound on representation complexity. |
| R38–R39 | Partial | Exact compression for identical static non-removing presence surveys is implemented and benchmarked. General hybrid compression remains provisional. Broader stability and performance studies remain open. |

[Cumulative backward stress](../../validation/cumulative-backward-stress-20261216.log)
and [presence backend comparisons](../../validation/presence-backend-comparison-20261216.log)
extend the measured domains. These experiments provide no uniform guarantees.

[Independent history calibration and compression measurements](../../validation/calibration-and-compression-20261216.status.txt)
cover pruned genealogies and overlapping cumulative records.

Run commands and numerical tolerances are recorded in the
[progress register](overnight_development_progress.md) and validation files.
The [scoped literature comparison](aim1_literature_comparison.md) identifies
related methods. No originality or computational superiority claim has been
established; broader literature and personal proof review remain open.
