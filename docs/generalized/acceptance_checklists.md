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
- [x] Rare callable pure-birth endpoint order-statistic check (8/8).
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
- [ ] Broader joint-law and rare time-varying path validation.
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
- [ ] Broad cumulative stress matrix and representation growth mitigation.
- Domain: measured fixtures only; no universal performance claim.
- Evidence: integrated-stress logs, full-regression-cumulative-6c95226 and
  cumulative-c2e-fixtures records. Longer schedules exceeded resource caps.
- Checkpoint: 6c95226 plus subsequent validation milestone.

## F — R26–R28 temporal aggregation

- [x] Implement temporal aggregation experiments and derived comparisons.
- [x] Validate against independent moment formulas, endpoint distributions and
  exact occurrence likelihoods. Focused tests: 18/18.
- Domain: linear birth-death examples and two heterogeneous windows.
  See temporal_aggregation.md and temporal-aggregation-20261216.status.txt for
  truncation bounds, timing and limitations. Separate peak memory remains open.

## G — observation-domain extensions

- [x] Known-removal presence, absence, survey and threshold operators.
- [x] Threshold coefficients and backward values checked against finite kernels,
  including rare detection and known-removal edge cases.
- [ ] Additional recorded demographic observation domains.
- Evidence: threshold status and earlier 300 operator checks in the register.
  Threshold tolerances 2e-13 absolute and 1e-12 relative for the rare case.
- Checkpoint: subsequent threshold milestone; runtime recorded in status.
  Peak memory not separately measured.

## H — R22–R25 positive divided differences

- [ ] Derive and implement positive divided-difference backend.
- [ ] Compare against derivative basis, finite state and high precision.
- [ ] Measure stability, runtime and memory. Checkpoint: 22991a3 baseline.

## I — R29–R37 positive matrix backward representations

- [ ] Implement embeddings, LF and observation lifts, smoothing and sampling.
- [ ] Validate dimension growth, R37 lower bounds and supported automata.
- [ ] Measure resources; overlapping matrix markers and hybrid compression
  remain provisional. Checkpoint: 22991a3 baseline.
