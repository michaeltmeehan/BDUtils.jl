# Aim 1 acceptance checklists

Evidence and numerical limits are maintained in
[the progress register](overnight_development_progress.md) and
[verification register](verification_register.md). Checkmarks denote
implemented and computationally checked domains only. Mathematical proofs
and literature novelty still require personal review.

## A — R16 analytical conditional sampling

- [x] Analytical one-step and schedule FFBS/BFFS, latent outcomes and lineage shifts.
- [x] Independent Yule, survey, occurrence and tip joint-law checks; tail controls.
- [ ] Exhaustive mixed observation and rare support validation.
- Domain: non-cumulative schedules; cumulative extension in D.
- Evidence: conditional suite 3,189 checks at 6c95226; full regression
  22,096 checks. Runtime and tolerances in the progress register.
- Checkpoint: 6c95226. Separate peak-memory profile for this package remains open.

## B — R17 continuous conditional simulation

- [x] Doob bridges, piecewise/callable rates, scheduled surveys, monitored
  removal/retention, reconstructed side branches and genealogy schedules.
- [x] Independent finite-state, order-statistic and rare constant-rate checks.
- [x] Rare callable pure-birth order-statistic and birth-death time-change
  endpoint checks (12/12).
- [ ] Broader mixed-regime rare endpoint stress tests.
- Domain: supported linear birth-death and explicitly monitored complementary
  channels; general multi-mechanism paths remain open.
- Evidence: 3,189 conditional checks, 22,096 full checks at 6c95226.
  Bisection tolerances and runtimes are in the progress register.
- Checkpoint: 6c95226. Peak memory not separately profiled.

## C — cumulative analytical inference

- [x] Marked forward PGFs, overlapping windows, outcome filters, scheduled
  observations and compatible genealogy.
- [x] Marked derivative-basis interval/point adjoints, boundary recursion,
  smoothing pairings and count allocation probabilities.
- [x] Functional and derivative backends checked against augmented finite state;
  both C2e cumulative fixtures reproduced.
- [ ] Broader stress tests and independent mathematical review of all domains.
- Domain: exact finite count bounds; population PGFs are untruncated.
- Evidence: cumulative-functional-smoothing and cumulative-c2e-fixtures
  records in validation; derivative results in cumulative-backward status.
- Checkpoint: 6c95226 plus subsequent derivative milestone. Resource results
  include process peak and allocations in cumulative-smoothing benchmark status.

## D — cumulative conditional trajectories

- [x] Boundary BFFS/FFBS with explicit population tail controls.
- [x] Continuous Doob paths with count-only and population changes,
  scheduled surveys/occurrences, genealogy points and side branches.
- [x] Overlapping-window and elementary event-time checks.
- [x] Rare callable cumulative path joint removal and event-side law checked
  with a removing survey (43 assertions).
- [x] Rare callable and piecewise-rate mixed bridges checked against independent
  finite-state population and survey-removal laws, 40 paths per regime.
- [ ] Larger rare-event joint-law studies across additional regimes.
- Domain: fixed start for continuous paths; random PGF starts supported for
  boundary skeletons. Unobserved events with no effect are marginalized.
- Evidence: cumulative-functional-smoothing status and subsequent bridge
  checks. Time inversion tolerance and limitations in cumulative_smoothing.md.
- Checkpoint: 6c95226 plus subsequent bridge milestone. Full path resource
  scaling remains open.

## E — R18 integrated validation

- [x] Seven C2e fixtures have independent executable comparisons, including
  cumulative smoothing and joint count coefficients.
- [x] Initial functional/derivative resource measurements for both cumulative
  fixtures; reference cutoff and tolerance records in validation.
- [x] Resource-limited stress matrix over population sizes, observation
  frequencies and heterogeneous schedules; limits and failures recorded.
- [x] Independent complete-history simulation, genealogy pruning, posterior
  rank and joint event calibration, including overlapping cumulative records.
- [x] Eight additional derivative-backward cumulative stress cases cover
  populations 1–24, overlapping counts 0–3 and heterogeneous scheduled reports.
  See the [stress measurements](../../validation/cumulative-backward-stress-20261216.log).
- [ ] General representation-growth mitigation remains open.
- Domain: measured fixtures only; no universal performance claim.
- Evidence: integrated-stress logs, full-regression-cumulative-6c95226 and
  cumulative-c2e-fixtures records; cumulative stress status includes
  populations 1–8 and count 2. Longer schedules and overlapping windows
  exceeded resource caps.
- Checkpoint: 6c95226 plus subsequent validation milestone.

## F — R26–R28 temporal aggregation

- [x] Implement temporal aggregation experiments and derived comparisons.
- [x] Validate against independent moment formulas, endpoint distributions and
  exact occurrence likelihoods. Focused tests: 18/18.
- Domain: linear birth-death examples and two heterogeneous windows.
  See temporal_aggregation.md and temporal-aggregation-20261216.status.txt for
  truncation bounds, timing and limitations. The
  [resource run](../../validation/aggregation-recovery-resource-20261216.log)
  recorded peak working set of 814,362,624 bytes.

## G — observation-domain extensions

- [x] Known-removal presence, absence, survey and threshold operators.
- [x] Threshold coefficients and backward values checked against finite kernels,
  including rare detection and known-removal edge cases.
- [x] Fully recorded unmarked binary population mechanisms, including
  offspring-specific and integrated event densities. The focused suite passed
  51 checks against independently composed finite-state kernels and a
  single-mechanism analytical likelihood.
- [ ] Genealogy-coupled and nonbinary recorded demographic events.
- Evidence: threshold status and earlier 300 operator checks in the register.
  Threshold tolerances 2e-13 absolute and 1e-12 relative for the rare case.
- Checkpoint: subsequent threshold milestone; runtime recorded in status.
  Peak memory not separately measured.

## H — R22–R25 positive divided differences

- [x] Implement positive basis, LF propagation, point updates and marked
  count recursion, including overlapping windows.
- [x] Compare against derivative basis, enumeration, marked coefficients and
  finite-state smoothing. Focused suites: 3,707 and 518 checks.
- [x] Implement forward pairing and conditional population extraction.
- [x] High-order, near coincident node, rare detection and near critical
  examples checked at 512-bit precision; see positive-stability status.
- [ ] Uniform stability and broad resource comparisons remain open.
- Domain: excludes thresholds and known survey removals. See
  [positive divided differences](positive_divided_differences.md).

## I — R29–R37 positive matrix backward representations

- [x] Implement matrix embeddings, LF and single marked interval lifts,
  point updates, finite-state reports, smoothing and phase sampling.
- [x] Compare scalar enumeration, Toeplitz products, Riccati ODE,
  marked coefficients, posterior probabilities and phase draws.
  Focused suite: 4,338 checks.
- [x] Implement static distinct-pole lower-bound example.
- [x] Compress identical static non-removing presence surveys and compare
  against expanded matrices and direct probabilities.
- [x] Measure presence growth and selected stability regimes; see
  positive-growth and positive-stability status records.
- [x] Compare construction cost and numerical error across three backends
  for distinct, identical and rare static presence reports.
- [ ] Broader resource and stability assessment remains open.
- Domain: subcritical product for phase sampling. General overlapping
  matrix markers and hybrid compression remain provisional.
  See [matrix realizations](positive_matrix_realizations.md).
