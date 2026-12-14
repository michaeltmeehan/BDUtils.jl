# Aim 1 generalized implementation plan

## Purpose and boundary

This plan maps the provisional root-level
[`aim1_specification.tex`](../../aim1_specification.tex) draft 0.1 onto this
repository after the C0 audit. The requested `docs/generalized/` location did
not exist at baseline. C1 implementation is now in progress under this plan;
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

### C1 — Generalized marked transition laws (current phase)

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

### C3 — Independent finite-state reference and population observations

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

C0 was preparation only. C1 is implemented separately in the working tree;
commit boundaries are left to the user. C1–C7 should each have explicit
testable evidence and a register update. R18 remains pending until the
integrated independent validation matrix has been run and recorded.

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

