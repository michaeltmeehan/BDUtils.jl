# Aim 1 generalized implementation plan

## Current programme status

See the [overnight register](overnight_development_progress.md),
[acceptance checklists](acceptance_checklists.md), and
[research validation status](research_result_validation.md) for current
domains and evidence. The phase descriptions below retain their historical
checkpoint context. The core analytical and conditional interfaces now
include cumulative counts; the positive backends are experimental.
Resource limits and remaining verification are tracked per package.

Earlier phase-status entries are historical; see the analytical recovery status and evidence near the end of this document for the current implementation.

## Purpose and boundary

This plan maps the provisional root-level
[`aim1_specification.tex`](../../aim1_specification.tex) draft 0.1 onto this
repository after the C0 audit. The requested `docs/generalized/` location did
not exist at baseline. C1–C2e and C3a are implemented; C3b is in progress;
the C0 baseline remains recorded below. The existing constant-rate API and multitype code remain
outside the planned refactor. Do not use these plans to silently fix or amend
mathematics in the specification; discrepancies belong in the verification
register and must be resolved explicitly.

## Repository baseline and reusable pieces

The baseline is `feature/generalised-sampling` at `d8ab05f`; the existing
worktree had untracked root copies of `aim1_specification.tex` and
`aim1_specification.pdf`, both preserved. The baseline suite passed 9,337 /
9,337 tests on Julia 1.13.3. Details, R01–R18 mapping, and known numerical
defects are in [`verification_register.md`](verification_register.md).

Reuse without changing behavior:

- `ConstantRateBDParameters` and checks in `src/parameters.jl` as the
  compatibility boundary for existing constant-rate helpers; define a distinct
  general-model type rather than widening old invariants carelessly.
- `src/pgf.jl` for the current constant-rate linear-fractional formulas,
  coefficient conventions, and tested truncated power-series operations.
  Encapsulate/reuse appropriate internals; do not duplicate series primitives.
- `src/simulation.jl` event records and Gillespie pattern for independent
  simulator design; keep simulation observation semantics explicit.
- `TreeSim.Tree` validation/traversal and `src/treesim_bridge.jl` extraction
  as an interoperability boundary. Do not interpret pruned trees as complete
  event histories.
- `src/likelihood_constant.jl` and validation records as convention references
  only; the new genealogy-compatible model has a different hidden-state
  likelihood and must not quietly replace the public likelihood.
- Existing tests establish constant-rate and current tree extraction
  regressions; add generalized validation in isolated files without changing
  multitype behavior.

## Source and test architecture

Proposed new single-type files, included after existing stable source unless a
shared abstraction is justified:

```
src/generalized/
  types.jl                 rates, piecewise schedules, observation records
  schedules.jl             time/event ordering and TreeSim schedule conversion
  transitions.jl           LF transition parameters, matrix reference, ODE
  marker_series.jl          truncated multivariate count-marker ODEs
  finite_state.jl          independently assembled truncated state reference
  observations.jl           population and genealogy-specific kernels
  forward_messages.jl      rational/coefficient forward representation
  backward_messages.jl     derivative-basis backward representation
  smoothing.jl              messages and cut-wise adjoint checks
  conditional_simulation.jl Doob transform and path sampler
```

Proposed test partition:

```
test/generalized/
  transitions.jl
  finite_state_reference.jl
  observations.jl
  genealogy_likelihood.jl
  messages_smoothing.jl
  conditional_simulation.jl
  calibration.jl
```

Keep the finite-state implementation independent: construct event and survey
rates directly from definitions, and do not call analytical kernels from
`observations.jl` or coefficient extraction from the rational engine. Share
only primitive types, validated schedules, and independent reference data.
Always report cutoffs and convergence; genealogy-compatible weights can have
positive row sums and are not automatically probabilities, so omitted mass
alone is not an error bound.

Observation semantics belong in records (what is measured, window, exact vs
aggregated, removal known/unknown, missing vs zero); computational forms belong
in transition/message types. Tree orientation and root/conditioning semantics
must be explicit at construction, not inferred from coefficient arrays.

## Phased plan C1–C7

### C1 — Generalized marked transition laws (complete)

Correct and isolate the critical constant-rate limit, then add a distinct
single-type model expressed as binary-replacement event outcomes. Derive the
marked quadratic directly from those outcomes. Implement LF PGF evaluation,
derivatives, constant matrix, forward/backward ODE, piecewise composition,
population transition coefficients, and finite multivariate marker-count
coefficients. Validate with analytical special cases, an independently
constructed finite-state generator, and selected simulator comparisons. Keep
scheduled observations separate, preserve the old constant-rate API, and do
not start C2 observation operators or later genealogy/filtering work. The
user-provided C1 brief supersedes the earlier C0 draft acceptance emphasis on
TreeSim event schedules; those conventions remain an open design item for
later genealogy likelihood work.

### C2 — Transition kernel and independent reference

Implement the generalized marked quadratic transition through LF parameters,
prefer parameter ODEs for variable rates with chronological interval
composition. Keep a constant-coefficient projective/matrix-exponential
reference. Establish stable critical/repeated-root and near-critical behavior
against an independent scalar Riccati/ODE solver, known pure birth/death and
critical cases, zero elapsed time, and existing constant-rate regression
fixtures. Make numerical failure explicit rather than denominator-clamping to
a plausible value.

### C3 — Analytical forward likelihoods

C3a introduces scalar numerator/denominator and positive-factorised
likelihood representations, validates mathematical primitives, compares
candidate representations (including the R24 positive grammar), and records
cutoff accuracy. Stability evidence selects the factor graph as the preferred
primary representation for nonnegative PGFs, with polynomial ratios retained
for signed/general weighted algebra. C3a does not implement
positive matrix realisations, matrix smoothing, or later C3b–C7 work. The
finite-state reference is complete from C2a–C2e and remains independent.

### C2 — Independent finite-state reference and population observations (complete)

Implement truncated population-state transition and survey/exact-occurrence
operators directly from event definitions. Include cutoff convergence
diagnostics and small-state direct enumeration. Validate multinomial survey
outcomes, known/unknown removal, presence/absence, thresholds, exact ordered
event-time densities, and missing versus observed zero.

### C4 — Reconstructed process and genealogy-compatible likelihood

Implement reconstructed-lineage probabilities/rates and hidden-count
genealogy-compatible interval generator, branching/tip/ancestor and terminal
mass-sampling updates. Match schedules and likelihood density conventions from
C1. Compare small trees and low hidden counts to independently assembled
finite-state weights; keep public constant-rate tree likelihood unchanged.

### C5 — Rational forward and derivative-basis backward messages

Build stable message representations around existing series primitives where
valid, with rational forward propagation and backward basis closure. Track
scaling/log likelihood, poles, cancellation and representation growth. Compare
each result to finite-state reference at increasing truncations; support a
transparent fallback. Exact symbolic closure is not evidence of stable floating
point evaluation.

### C6 — Smoothing and conditional paths

Implement forward-backward boundary messages, cut-invariant likelihood,
smoothed state distributions and FFBS/BFFS. Add continuous-time Doob
transforms, exact-event and scheduled-event handling, and cumulative-count
budgets. Use exact Yule bridge marginals/order statistics, pure-death bridges,
and finite-state enumeration as independent benchmarks.

### C7 — Calibration, efficiency, and public API review

Run independent complete-history simulation/pruning/observation calibration,
posterior-rank diagnostics and coverage/joint-path checks; benchmark runtime,
memory and numerical error against cutoff/count complexity. Align literature
comparisons only after matching density conventions. Document limitations and
evidence status, then propose a narrow public API with examples. No promotion
from provisional status until acceptance evidence is reviewed.

## C1 detailed acceptance criteria

C1 is now in implementation. Accept it only when:

1. **Model isolation:** new generalized single-type types live in the proposed
   namespace/file boundary; `ConstantRateBDParameters`, exported signatures,
   and multitype source are unchanged.
2. **Rates:** constant and piecewise schedules validate finite nonnegative
   rates, ordered finite breakpoints, right-continuity convention, and
   non-explosive/local-bounded domain. Evaluation immediately before/at/after
   each breakpoint is deterministic.
3. **Transition methods:** PGF evaluation, derivative, population coefficients,
   constant fundamental matrix, forward ODE, backward ODE and piecewise
   composition agree within declared tolerances. Solver failures, non-finite
   results and singular normalization raise errors.
4. **Marked counts:** multivariate count coefficients match independent
   Poisson sampling formulas for multiple labels; document truncation growth
   and piecewise-rate extraction limitations.
5. **Independent checks:** test zero rates/time, pure birth/death, critical and
   near-critical limits on both sides, sampling-only removal regimes,
   recorded birth/death outcomes, channel aggregation, forward/backward and
   matrix/ODE agreement, an independently assembled finite-state generator,
   normalization, and selected seeded simulation comparison.
6. **Scope:** keep scheduled surveys, tree conditioning, smoothing and
   conditional paths out of C1. The full baseline suite must pass; multitype
   source and behavior remain untouched.
7. **Documentation:** supported rate/outcome/marker domain, numerical
   tolerances, worked multiple-marker time-varying example and unresolved
   limits appear in `transition_laws.md` and the verification register.
8. **Regression and scope:** the full baseline suite still passes unchanged;
   multitype tests/source are untouched; solver dependency and Julia
   compatibility are documented; no unrelated files are changed.
9. **Traceability:** C1 maps to R01–R05, with each equation status and any
   specification discrepancy logged in `verification_register.md`.

Passing C1 establishes generalized marked transition laws within the
documented event/rate domain. It does not establish scheduled observation
operators, tree likelihoods, smoothing, or conditional simulation.

## Outstanding mathematical and software decisions

The specification itself identifies unresolved absolute genealogy density,
empty versus missing genealogy, founders/assignments, coincident survey and
genealogical event order, intermediate genealogical mass sampling, and
numerical stability/error bounds. Repository-specific outstanding points:

- Critical and near-critical closed forms are defective; determine robust
  parameterization/limits, then independently validate without silently
  changing specification claims.
- Reconcile `ψ=0` as valid population dynamics with tree-likelihood
  inadmissibility; the population transition must still work in this limit.
- Confirm relation of `ρ₀` terminal sampling to specification `ρ`, and whether
  contemporaneous observation is terminal only or can occur at internal
  scheduled times.
- Select event schedule ordering at shared timestamps and define whether
  TreeSim root time is origin, crown, or query boundary.
- Decide whether generalized trees represent ordered daughters, labelled tips,
  or unordered topology, and where factors of two enter.
- Choose finite-state truncation/convergence/error diagnostics for
  non-substochastic genealogical weights; avoid unsupported certified bounds.
- Choose rational/derivative basis, scaling, pole handling and finite-state
  fallback criteria after comparative numerical experiments.
- Select ODE solver and dependency compat. `OrdinaryDiffEq` is the recommended
  SciML component for time-varying rates, with selectable stiffness behavior;
  preserve constant-rate matrix/closed forms and avoid mandatory broad
  `DifferentialEquations` meta-dependency unless additional solvers are needed.
- Current `Project.toml` permits Julia 1.11/1.12, while baseline runs on
  1.13.3; decide intended compat policy before adding dependencies.
- Separate established branching/filtering/Doob-transform methods from claimed
  novelty and perform the specification's literature comparison during
  validation/publication review.

## Phase exit criteria

C0 was preparation only. C1 and C2a–C2e are implemented; C3a is implemented;
commit boundaries are left to the user. C1–C7 should each have explicit
testable evidence and a register update. R18 remains pending until the
integrated independent validation matrix has been run and recorded.

## C3b status (partial)

`PositiveForwardLikelihood` integrates the C3a positive graph with explicit
normalized-PGF metadata and accumulated log scaling. LF interval composition
and genealogy-compatible `g'(z)^k` multiplication are exposed. Complementary
occurrence updates support hidden/reconstructed sources and removal filtering.
The independent finite-state reference and legacy genealogy likelihood are
unchanged. Scheduled observation closure and genealogy event algebra remain
incomplete; unsupported cases raise explicit errors. Focused interval and
complementary-occurrence identity checks are included. Full C3b acceptance and
numerical/performance reporting remain pending.

## C3b.2–C3b.5 progress (partial)

The model/time interval overload now builds marginalized population LF
transitions or genealogy-compatible transitions with explicit competing
hazards and compatible birth/death terms. It accepts constant, piecewise and
callable rates, distinguishes missing genealogy from an observed empty
schedule, and carries accumulated message scales. Positive scheduled exact
count/range, presence, absence, unrecorded survey, and genealogical branching,
tip, ancestor and terminal operators have been added. C3b.2 elementary
validation and C3b scheduled/genealogical operator checks are recorded in the
verification register. Threshold fallback, cumulative markers and integrated
analytical filtering remain outstanding; this does not complete C3.

## C2a — Finite-state observation operators

`finite_state.jl` and `observations.jl` provide the independent truncated
state-space reference and directly enumerated observation matrices. Kernels
are built from biological event outcomes, distinguish scheduled probabilities
from exact-event densities, and expose transpose adjoints. Reconstructed
lineages are part of the conditioning state `(k,i)` and cannot be removed
before their future genealogical event. Validation enumerates small labelled
outcomes and covers both `k=0` and `k>0`. This subphase excludes backward
filtering/smoothing, cumulative counters, TreeSim conversion, and subsequent
analytical backends.

## C2b — Finite-state filtering and smoothing

`finite_state_smooth` composes population or fixed-`k` genealogy-compatible
interval operators with C2a event/survey kernels. It records forward and
backward pre/post messages with independent log rescaling, supports
constant, piecewise-constant, and callable rates, and computes conditional
hidden/total population summaries at event boundaries and requested times.
Validation includes direct enumeration of a complete small joint record,
pure-birth and pure-death bridges, time-varying propagation, empty versus
missing genealogy, and forward/backward cut invariance. Cumulative counters,
TreeSim conversion, and C2c–C2e remain out of scope.

## C2c — Cumulative-count augmentation

`cumulative_counts.jl` adds `CumulativeCountObservation` and
`finite_state_cumulative_smooth`. Each active window appends a bounded integer
accumulated-count coordinate; the biological event generator is enumerated
directly and a transition exceeding the reported total is killed without
renormalizing its source state. At a window start the coordinate is initialized
to zero; at its end only states equal to the observed total survive and the
coordinate is extracted. The interval convention is `[start, stop)`. Exact
occurrence densities inside windows increment every active matching window.
Simultaneous survey or genealogy events at a count-window boundary are
rejected as ambiguous. The configured `max_states` limit fails explicitly.

The engine also composes fixed-`k` genealogy-compatible intervals, branching,
tip, ancestor and terminal operators, scheduled surveys, and counter activation
and extraction through rectangular operators with transpose adjoints. Exact
occurrences split their latent outcomes before window-specific increment rules
are applied. It returns joint smoothed PMFs and reuses C2b population summaries
at pre/post boundaries and query times. Validation now covers independent C1
marker coefficients, direct small genealogy enumeration, and forward/backward
identities; detailed evidence and remaining selector limits are in the
verification register. The generator remains an independent finite reference,
not a C1 marked-PGF construction.

## C2d — Genealogy integration and likelihood reconciliation

The initial C2d implementation adds `MechanismRole` with genealogical,
complementary, and demographic values while retaining the legacy positional
mechanism constructor. TreeSim conversion is provided by
`treesim_genealogy_schedule`; its contract requires explicit origin, horizon,
continuous rates and optional terminal mass-sampling probability. It returns
a `GenealogySchedule`, `k0`, and event lineage-count bookkeeping.

This phase remains **in progress**. [`genealogy_conventions.md`](genealogy_conventions.md)
fixes an oriented, labelled, ranked stem-origin event-time measure and derives
its no-sample PGF/subtree factors. C2d computational regressions now cover the
elementary likelihood matrix, constant/piecewise/callable propagation identity,
TreeSim-to-manual schedule equivalence, and mixed complementary observation
integration with smoothing. The acceptance results and explicit tolerances are
in the verification register. These checks do not establish general TreeSim
shape-quotient equivalence or personal verification of the time-inhomogeneous
PGF derivation. Separate those mathematical questions from computational
status. C2e follows below; do not start C3–C5 as part of that work.

## C2e — Adaptive truncation and integrated finite-state validation

`truncation_diagnostics` compares full smoother outputs at successive
population cutoffs. It reports absolute log-likelihood differences, zero-
extended hidden and total PMF total-variation distances, absolute and relative
mean/variance differences, requested quantile differences, and probability at
the upper population state. Boundary and intermediate query times are included
when present in both results. Impossible records are retained and cannot
establish convergence. Exact cumulative-count supports remain bounded by
their observed totals; only population support is approximate.

`adaptive_finite_state_smooth` accepts a runner, initial and maximum cutoffs,
factor or callable growth, consecutive successful comparisons, explicit
metric tolerances, and state/matrix-entry limits. It reports every attempted
cutoff, the largest successful result and a status such as `:converged`,
`:max_cutoff_reached`, `:max_states_reached` or `:max_matrix_entries_reached`.
Fixed-cutoff smoothers and the historical likelihood-only diagnostic runner
remain available. Convergence is empirical; it is not a rigorous error bound.

The reproducible C2e datasets are listed in
[`C2E_REFERENCE_DATASETS.md`](../../test/generalized/C2E_REFERENCE_DATASETS.md)
with model/record definitions, times, tolerances, log likelihoods and stored
smoothed PMFs. They cover occurrences, count and presence surveys, partial
removal, genealogy-only and combined genealogy records, overlapping counts,
and callable/time-varying rates. C2e does not change the legacy genealogy
likelihood or tree reference measure and does not begin analytical backends.


## Analytical recovery status

The recovery specification and current executable-evidence checklist are in
[`analytical_recovery_specification.md`](analytical_recovery_specification.md)
and [`analytical_recovery_progress.md`](analytical_recovery_progress.md).
Non-cumulative analytical forward/backward recursion and smoothing are being
integrated; cumulative analytical windows, sampling paths, and the later
positive matrix methods remain deferred. The recovery is not complete until
all checklist acceptance gates and final regression checks pass.

## Current cumulative analytical forward work

The positive forward representation now has finite marker-valued LF
composition and `positive_cumulative_forward_filter` for continuous marked
mechanism counts combined with scheduled count/presence/absence/survey
observations. It supports multiple overlapping windows, outcome and
outcome-index selectors, exact count selection at each window's stop, and
piecewise/callable rates. Marker count truncation is exact; the population PGF
is untruncated. The driver activates marker coordinates at window starts and
extracts each exact count at closure; intermediate history messages carry only
currently open coordinates, with `history_active_windows` mapping them back to
the input schedule. The final message retains the full coordinate shape for
compatibility. This is forward-only. Exact occurrence records on hidden individuals support
offspring-0 removal, offspring-1 retained events and offspring-2 births, with
the appropriate hidden-population shift and outcome-specific count increments.
Reconstructed offspring-1 occurrences use the existing `k` factor;
offspring-2 side-branch births use the ordered `2k` convention and add one
hidden individual. The reconstructed-lineage count propagates through
continuous intervals using the existing genealogy derivative factor.
Scheduled branching, tip, ancestor and terminal point operators apply
coefficientwise; branching and tip events update the lineage count, and
matching active mechanism windows receive the point-event marker increment.
Other occurrence source/outcome combinations, backward marker
activation/extraction adjoints, cumulative backward messages and smoothing are
not yet implemented.
Independent evidence and tolerances are recorded in the overnight development
progress register.

The backward derivative-basis API now includes
`backward_linear_event_count(rate, duration, count)` for the exact offspring-1
case: conditional on population `n`, each individual contributes an
independent Poisson event process and the observation is an exact total count.
The finite likelihood is expanded as a positive combination of falling
factorials at node `exp(-rate*duration)`. This is an independently checked
C3c subcase only; marked population-changing interval adjoints, counter
activation/extraction adjoints, and general cumulative smoothing remain open.

## Current cumulative conditional-trajectory seed case

`homogeneous_poisson_cumulative_bridge_sample` samples event times for a
single homogeneous Poisson process conditioned on one or more exact
cumulative windows, including overlapping windows. It enumerates the
compatible event counts over disjoint boundary segments using exact Poisson
weights, samples event times uniformly within each segment, simulates
unconstrained gaps independently, and reports the exact cumulative-record log
likelihood. This is an elementary static-population/self-event law; it does
not implement a birth-death Doob bridge, analytical FFBS/BFFS over population
states, or population-changing events. The event-allocation enumeration has an
explicit `max_allocations` cap.

## Aim 1 overnight delivery

The analytical reconstruction and conditional simulation programme is
implemented in the domains recorded in the [acceptance checklists](acceptance_checklists.md).
The [consolidated report](aim1_consolidated_report.md) links the regression
checkpoint, independent comparisons and resource limitations. General
overlapping matrix markers and hybrid compression remain provisional.
