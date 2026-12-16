# Aim 1 verification register

Current programme evidence is consolidated in
[research result validation](research_result_validation.md) and the
[acceptance checklists](acceptance_checklists.md). The historical C0 mapping
below records the initial assessment and is superseded where implementation
and validation have since been added.

Earlier phase-status entries are historical; see the analytical recovery status and evidence near the end of this document for the current implementation.

## C3b implementation status (partial)

Added `PositiveForwardLikelihood` with separate normalized-PGF metadata and
accumulated log scaling, LF interval composition (including `g'(z)^k`), and
complementary occurrence updates. Focused tests compare interval composition
and the standard occurrence formula against direct identities.

### C3b complementary occurrence discrepancy and recovery

The initial failing regression was `C3b positive forward interval and
occurrence` in `test/runtests.jl` (then line 86). It reported actual
`0.8080579447713897` versus expected `0.7265731100045268` at `z=0.2` and
stopped at the `@test` expression in that testset. The fixture used event
outcomes offspring 0 with probability 0.4 and offspring 2 with probability
0.6, while the expected value assumed complementary removal/retention
probabilities `r=0.4`, `1-r=0.6`. Offspring 2 is a branching event, not
retention. The test therefore compared different event models.

The corrected operator uses the model's marked offspring-0 outcome as hidden
removal and offspring-1 outcome as retention. It applies the oracle
`ω[r+(1-r)z]M′ + kω(1-r)M`; offspring-2 outcomes are explicitly rejected for
this complementary occurrence operator. The regression now uses `r=.25`,
`ω=.4`, `M=z^3`, and `k=2`, yielding coefficients `[z²]=0.3`, `[z³]=1.5`,
likelihood `1.8`, and conditional probabilities `1/6` and `5/6`. Positive
coefficients agree with the independent finite-state event matrix. Further
tests cover constant, point-mass, geometric and negative-binomial inputs,
`k=0/2`, removal probabilities `0/.25/1`, and known/unknown removal filters.
The two finite-support likelihoods agree exactly; geometric and negative-
binomial inputs are compared against the finite-state kernel at cutoffs 40,
80 and 160, including total likelihood and normalized output coefficients.

This resolves the occurrence discrepancy within that documented outcome
domain; it does not complete C3b. The finite-state operators remain the
independent reference.

Status snapshot for Phase C3a, 15 December 2026. The mathematical sources are
[`aim1_specification.tex`](../../aim1_specification.tex) (draft 0.1). The
specification itself says independent computational validation and personal
verification remain outstanding; this register keeps derivation status
separate from evidence obtained in this repository. The supplementary
specifications `aim1_supplement.tex` and `aim1_supplement2.tex` extend the
register to R19–R39; those results remain provisional unless evidence below
explicitly says otherwise.

## C3a analytical likelihood representation

`src/generalized/rational_likelihood.jl` implements scalar polynomial ratios;
`positive_likelihood.jl` implements an experimental factorised positive graph
of constants, monomials, resolvents, sums and products. Negative-binomial and
resolvent checks select the positive graph as preferred primary representation
on nonnegative PGF likelihoods; polynomial ratios remain the signed/general
secondary representation. Neither is a complete message or matrix backend.

Targeted tests use direct polynomial/LF identities, negative-binomial formulas,
and a 128-bit BigFloat rare-presence oracle. The reproducible sweep is
`validation/c3a_nb_sweep.jl`. Expanded-ratio Float64 error reaches `1.2e-4` at
`η=.9,d=10`, order one at near-unit poles by `d=10`, and high-index coefficient
relative error is about 0.64 at `η=.1,d=20,n=100`. At `η=.99,d=100`, 256-bit
evaluation still loses the result. A local `d=20,η=.9` microbenchmark took
about 10 ms/10k factor-tree evaluations versus 0.6 ms for the ratio; the
factor tree allocates more. Full package test/precompile results are reported
below.

Confirmed preliminary discrepancies and disposition:

- `compose_transitions` docstring described map nesting in the wrong order;
  corrected to say chronological `first` then `second`.
- `transition_piecewise` seeded Float64 identity; now seeds and converts using
  promoted time/rate/marker precision. A BigFloat transition regression passes.
- Scheduled survey enumeration used integer `binomial`, overflowing at
  cutoff 80 (`binomial(67,30)`). It now evaluates binomial weights from log
  coefficients; all seven C2e cases run through cutoff 80.
- LF coefficient admissibility: `transition_coefficient` now distinguishes
  `:probability`, `:subprobability`, `:weighted`, and default `:auto`. Auto
  accepts finite nonnegative LF parameters with η<1 and total mass at most one;
  probability mode additionally requires unit mass, while weighted mode allows
  signed parameters and evaluates integer powers directly. No coefficients are
  clipped. `evaluate` remains a general weighted scalar evaluator and only
  raises at an exact pole; callers needing PGF guarantees should use the
  coefficient admissibility policy.
- Non-augmented genealogy surveillance semantics: existing C2d tests establish
  that selected genealogical mechanisms remain in the full competing hazard,
  while only unselected mechanisms supply compatible hidden birth/death
  transitions. This matches the restricted reference interpretation when a
  selected channel is under genealogical surveillance: unobserved events kill
  the no-event interval, while exact occurrences use separate density kernels.
  Complementary channels can be observed/count-augmented outside the genealogy
  list. This is not interchangeable with omitting that channel from the
  competing hazard; “unobserved” here means no event was recorded over the
  interval, not that the mechanism was unmonitored.
- Augmented versus non-augmented generators: added direct equality tests for
  population and fixed-k genealogy intervals against zero-counter augmented
  generators with matching roles. This covers the stated elementary model,
  not every event outcome combination.

Actual C2e cutoff log likelihoods at 20/40/80 and absolute successive
differences are:

| Dataset | log L at 20 | log L at 40 | log L at 80 | Δ(40,80) |
|---|---:|---:|---:|---:|
| population_occurrences | -3.307790370939858 | -3.307790370719080 | -3.307790370719079 | 8.9e-16 |
| scheduled_counts_presence | -0.634763298649774 | -0.634763298649668 | -0.634763298649668 | 3.3e-16 |
| combined_partial_removal | -0.781487831325029 | -0.781487831325028 | -0.781487831325030 | 1.9e-15 |
| reconstructed_genealogy | -3.321196856701582 | -3.321196855035198 | -3.321196855035195 | 2.7e-15 |
| genealogy_complementary | -5.583507587450172 | -5.583507585359795 | -5.583507585359794 | 1.8e-15 |
| overlapping_cumulative_counts | -3.963431744251354 | -3.963431744251354 | -3.963431744251354 | 4.4e-16 |
| time_varying_rates | -2.274042194919442 | -2.274042195005299 | -2.274042194841693 | 1.6e-10 |

All seven stored cutoff-40 likelihoods agree with cutoff 80 within 2.1e-9.
Posterior PMFs were also compared at all common query times: 20→40 maximum TV
by dataset is `2.21e-10, 1.06e-13, 1.64e-15, 1.67e-9, 2.09e-9, 1.95e-16,
1.86e-10`; 40→80 maximum is `2.91e-10`. Maximum mean/variance differences are
`3.92e-8`/`7.30e-7`, quantiles do not change on tested supports, and upper
boundary mass is below `6.6e-21`/`1.7e-45`. These are empirical fixture checks.

## Supplementary research-register mapping (R19–R39)

The source specifications classify these results as provisional mathematical
developments. “Derived” below reports their status in the specifications; it
does not mean independently reviewed or computationally validated by this
repository. C3a primitive tests validate only the specific scalar operations
identified above.

| ID | Result | Specification status | Repository implementation / validation status |
|---|---|---|---|
| R19 | General backward closure criterion | Proof recorded | Not implemented or computationally validated |
| R20 | Representation-size bounds | Proof recorded | Not implemented or computationally validated |
| R21 | Nonnegative derivative-basis impossibility | Proof recorded | Not implemented or computationally validated |
| R22 | Divided-difference basis and presence updates | Proof recorded; limited exact arithmetic checks reported in supplement | No R24 presence backend; no independent repository validation |
| R23 | Positive interval and observation closure | Proof developed; marked composition needs review | Not implemented or computationally validated |
| R24 | Positive factorised rational forward PGFs | Partial; marked implementation open | Scalar unmarked positive-expression prototype implemented; selected algebra identities tested, not a complete marked backend |
| R25 | Divided-difference smoothing | Derived | Not implemented or computationally validated |
| R26 | Continuous-count versus scheduled-survey discrepancy | Derived | Not independently reproduced in repository |
| R27 | Coupling and conditional error bounds | Proof recorded | Not implemented or computationally validated |
| R28 | Numerical/statistical comparison | Pending | Not implemented or computationally validated |
| R29 | Positive matrix coefficient extraction | Proof recorded; standard algebra | Not implemented or computationally validated |
| R30 | Positive matrix interval propagation | Derived | Not implemented or computationally validated |
| R31 | Positive event and survey updates | Derived | Not implemented or computationally validated |
| R32 | Finite-state reporting and thresholds | Derived; spectral condition explicit | Finite-state threshold operators exist from C2; R32 matrix/spectral claims not validated |
| R33 | General positive matrix closure | Proof recorded for stated class; overlapping windows provisional | Not implemented or computationally validated |
| R34 | Matrix Riccati and vector ODEs | Derived | Not implemented or computationally validated |
| R35 | Matrix analytical smoothing | Derived | Not implemented or computationally validated |
| R36 | Phase-type conditional population sampling | Derived under additional positive-realisation assumption | Not implemented or computationally validated |
| R37 | Matrix dimension lower bound | Proof recorded | Not implemented or computationally validated |
| R38 | Compression and hybrid algorithms | Outstanding | Not implemented or computationally validated |
| R39 | Comparative computational validation | Outstanding | Not implemented; no comparative benchmark performed |

## Repository baseline

- Branch: `feature/generalised-sampling`, HEAD `d8ab05f` (`Reconcile dependencies with Julia 1.13.3`).
- Existing worktree additions: root `aim1_specification.tex` and
  `aim1_specification.pdf` were untracked before Phase C0; preserved unchanged.
- Julia: 1.13.3. `julia --project -e 'using Pkg; Pkg.test()'`: **pass**,
  9,337 / 9,337 tests (`BDUtils constant-rate core`).
- `docs/generalized/` did not exist at baseline. This phase adds only this
  register and `implementation_plan.md`.

## C1 implementation evidence

## C2a observation-operator evidence

The observation layer in `src/generalized/observations.jl` builds sparse
matrices directly from individual detection/removal outcomes and C1 event
outcomes. Supported kernels include exact occurrences (hidden/reconstructed
sources; known/unknown removal), scheduled exact/interval/threshold counts,
presence/absence, unrecorded surveys, reconstructed branching, tips (known or
unknown removal), sampled ancestors, and terminal mass sampling. Matrices use
post-hidden-population rows and pre-hidden-population columns. Forward action
is `K*f`; backward action is its transpose `K'*b`. Survey observations are
probabilities; exact occurrence and genealogy events are densities. `k=0`
recovers the population survey/exact-occurrence operators.

The duplicated outer constructor for `MarkedBranchingMechanism` was replaced
with an equivalent validating inner constructor. Existing probability-sum,
mark-dimension, nonempty-outcome, and rate checks are preserved. `Pkg.resolve()`
and `using BDUtils` succeeded without the previous method-overwrite warning.

Direct validation includes labelled small-population outcome enumeration,
presence/absence partitioning, known/unknown removal marginalization, p/r
boundary values, k=0 and k>0 cases, impossible outcomes, thresholds and finite
interval sums, genealogy event edge cases, and forward-adjoint identities.
Focused observation tests pass **38/38**. The initial regression baseline
(`Pkg.test()` before this phase's edits) passed **9,468/9,468**. The final
`Pkg.test()` passed **9,505/9,505** (19 finite-state foundation, 38 C2a
operators, 64 repeated-root, 48 generalized-transition, 9,337 existing core).
`Pkg.precompile(); using BDUtils` passed, with no constructor warning.

Validated for C2a: direct finite kernels in the listed core classes, their
matrix adjoints, event density versus scheduled probability distinction, and
reconstructed-removal incompatibility.

## C2b filtering/smoothing evidence

`src/generalized/filter_smoothing.jl` consolidates the C2a filter into
`finite_state_smooth`; `finite_state_filter` delegates to the same engine.
It returns normalized forward/backward pre/post messages with independent
log scales, event and interval contributions, likelihood identities at stored
times, and smoothed hidden/total PMFs plus moments, quantiles, and equal-tail
intervals. Origin, horizon, observations, piecewise breakpoints, caller
provided callable-rate change times, and query times are kept as distinct
schedule boundaries. Constant intervals use matrix exponentials; piecewise
rates split at boundaries; callable rates use a SciML matrix ODE. Manually
specified genealogy schedules update `k` at branching and tip events. Missing
genealogy and `GenealogySchedule([])` use different interval laws.

The C2b tests pass **32/32**. They include an independent small-state
enumeration of a two-survey joint likelihood and intermediate smoothed PMF
(rtol `2e-12`, atol `1e-14`), pure birth/death bridges (rtol `2e-10`, atol
`2e-12`), forward/backward identities through schedule boundaries (max error
`2e-10` in the enumeration example), callable ODE comparison (rtol `2e-9`,
atol `2e-11`), independent forward/backward rescaling, a 1,000-observation
underflow stress case, impossible records, and a combined manual genealogy
example. Two runnable worked examples are in [`c2b_examples.md`](c2b_examples.md).

Final C2b regression: `julia --project -e 'using Pkg; Pkg.test()'` passed
**9,539/9,539** tests (20 finite-state foundation, 38 C2a, 32 C2b, 64
repeated-root, 48 generalized transitions, 9,337 existing core).
`Pkg.precompile(); using BDUtils` completed without warnings.

Limitations and discrepancies: genealogy-compatible rate construction
classifies offspring-2 outcomes as births and offspring-0 outcomes as deaths;
use `genealogy_mechanisms` to keep genealogical sampling out of those terms
while retaining its competing hazard. The model has no intrinsic biological
role labels, so this mapping is caller supplied. Callable discontinuities must
be listed in `rate_change_times`; otherwise the ODE solver treats rates as
continuous across them. Truncation remains killed and convergence empirical,
not bounded. Absolute genealogy density, daughter assignment, and
conditioning conventions remain unresolved. C2d–C2e and C3–C5 have not begun.

## C2c cumulative-count evidence

`src/generalized/cumulative_counts.jl` adds validated labelled windows and a
direct augmented finite-state generator. A state is indexed by hidden
population and accumulated counts for currently active windows. The count
support is exactly `0:observed_total`; `nmax` remains the separate killed
population cutoff. Overshooting count transitions are killed in the generator
diagonal with no renormalization. Window starts initialize at zero and window
closures extract only the observed total. `[start, stop)` is the convention;
ties between a point observation and a window boundary are rejected. The
augmented genealogy generator uses the C2b full competing-event diagonal
`-γ(k+i)` and independently enumerates compatible outcome transitions: hidden
birth `λi`, reconstructed side branch `2λk`, hidden death `μi`, retained
occurrence `(k+i)ω(1-r)`, and hidden removal `iωr`. Reconstructed removals are
excluded. Explicit `genealogy_mechanisms` keep sampling channels in the
competing hazard and activate their compatible interval transitions only when
their cumulative windows are active. For `k=0` without genealogy, the generator
reduces to the population generator; an explicitly observed empty genealogy
retains C2b's distinct conditioning semantics.

Exact occurrence densities are split into separate latent offspring-outcome
operators. Each operator increments every matching active window whose
outcome selector includes that outcome; only after counter updates are
compatible latent outcomes summed. Tip, branching and ancestor point events
also update matching active counters, and rectangular counter activation and
extraction are reversed by their exact matrix transposes. C2b `_summary` is
reused for pre/post and intermediate marginal hidden/total PMFs, moments,
quantiles and credible intervals.

Focused tests pass **64/64**. Independent bases and tolerances:

- Fixed population, rate-`λ` self-event Poisson process: `exp(-λT)(λT)^y/y!`
  and the conditional midpoint `Binomial(y, 1/2)` smoothing law (rtol
  `2e-12`, atol `1e-14`).
- Two overlapping windows: independent Poisson counts on their three disjoint
  subintervals, summed over feasible triples (same tolerance).
- Perfect-detection presence survey: unit likelihood multiplier while the
  count remains unresolved.
- Callable rate `λ(t)=0.2+0.1t`: the integrated Poisson mean is `0.25`,
  checked against `exp(-0.25)×0.25` and the independent C1 marker-series
  coefficient (rtol `2e-8`, atol `2e-10`). Piecewise rate mean `0.38` is
  checked against `exp(-0.38)×0.38` (rtol `2e-12`, atol `1e-14`).
- Exact event density plus cumulative total: one fixed-time density `λ` and
  one residual Poisson event (`λ exp(-λT) λT`, same tolerance).
- Exact event consuming two overlapping windows: the fixed-time event uses
  its density operator and increments both active counters; independent
  residual Poisson increments leave only the final disjoint interval available,
  giving `λ exp(-λT) × λ(0.25)` (same tolerance).
- Callable and piecewise-constant Poisson rates: integrated hazard `0.25` and
  `0.38`, respectively; callable ODE comparison rtol `2e-8`, atol `2e-10`,
  piecewise matrix exponential rtol `2e-12`, atol `1e-14`.
- Joint two-marker C1 comparison for independent Poisson channels, plus C1
  recorded-birth, recorded-death and outcome-filtered removal coefficients
  (rtol `2e-8`, atol `2e-10`).
- Fixed-`k` augmented generator against the existing C2b genealogy generator
  with counters inactive, and `k=0` reduction against the population case
  (matrix max error zero for the checked toy model).
- Manually scheduled genealogy with cumulative sample count, removing tip,
  intervening removing survey, branching event and sampled ancestor. The
  mixed tip/survey/count record has independent path enumeration
  `0.6 × (0.3×0.25) × exp(-0.3×0.5)` (rtol `2e-10`, atol `2e-12`); branch and
  ancestor likelihoods are independently enumerated from their event density
  and piecewise constant competing hazards (rtol `2e-9`, atol `2e-11`).
- Genealogy-compatible removing and retained occurrence paths are checked
  separately. The removing-only count has a closed-form competing-hazard
  likelihood; the retained-only count is compared with a separately written
  four-state generator on `(i,c)` (rtol `2e-12`, atol `1e-14`).
- Unknown exact removal with overlapping outcome-filtered windows is checked
  against direct enumeration of the two latent outcomes before summation;
  known removed and retained records are checked separately. Outcome-index
  filtering is also checked for two same-offspring latent outcomes.
- Forward/backward identities across interval, observation, activation and
  extraction boundaries; joint and marginal PMF normalization; pre/post
  removing-survey summaries; zero-probability count records; explicit boundary
  and ambiguous same-time observation rejection. The focused invariant tolerance is `2e-8` for scaled
  forward/backward likelihoods and `1e-12` for PMF normalization.

The engine supports population-based and fixed-`k` genealogy-compatible
intervals; constant, piecewise-constant and callable rates; overlapping
windows; exact event outcomes; scheduled surveys; manual branching, tip,
ancestor and terminal observations; forward/backward scaling; and smoothed
joint/marginal population summaries. An end-to-end runnable mixed example is
in [`transition_laws.md`](transition_laws.md). The dense propagator state size
is `(nmax+1) × prod(count_j+1)` for active windows, capped by `max_states`
(default 2,000,000). Before allocation the engine estimates all dense interval,
observation, activation and extraction matrix entries and rejects plans above
`max_matrix_entries` (default 25,000,000). This bounds stored operator memory;
matrix exponential and ODE workspaces add transient cost. Exceeding either cap
raises `ArgumentError`. No count approximation or constraint downgrade is
used.

Remaining limits: genealogy point operators (`:tip`, `:branching`, `:ancestor`)
use their own rate/status records and accept offspring-class selectors, but
reject latent outcome-index selectors. Genealogy-compatible cumulative
likelihoods still inherit C2b's specified assignment convention and unresolved
absolute tree-density interpretation. Ties at cumulative boundaries are rejected. Exact observed
events occur at isolated schedule times between open interval propagations, so
their density operator consumes the count while interval propagation handles
other events on the open intervals. Broad C2d/C2e and analytical backends have
not been started.

Final `julia --project -e 'using Pkg; Pkg.test()'` passed **9,603/9,603**
tests (64 C2c, 20 finite-state foundation, 38 C2a, 32 C2b, 64 repeated-root,
48 generalized transitions, and 9,337 existing core). Package precompilation
and `using BDUtils` also succeeded.

The canonical specification was copied byte-for-byte to this directory; the
root copies remain untouched. The repeated-root and near-critical scalar
transition formulas were corrected with an analytic `sinhc` expression for
`gamma_bd` and a direct stable projective denominator for `beta_bd`. The
unmarked repeated-root regression checks the correct limit
`ξ=η=cτ/(1+cτ)`, `β=(1+cτ)^(-2)`; `ξ` is the extinction mass. `E_constant` and
`g_constant` also have explicit repeated-root solutions, and the no-sampling
power-series helper reuses the scalar coefficients. These changes are isolated
in the existing constant-rate source files and tests.

The repeated-root test group passes **64/64**, including `E_constant`,
`g_constant`, and the no-sampling power-series boundary.

New code is under `src/generalized/` with event-outcome model types, marked
quadratic coefficient construction, LF evaluation/derivative/coefficient
extraction, constant matrix, forward ODE, backward ODE, piecewise interval
composition, and truncated multivariate marker series. It uses
OrdinaryDiffEq/Tsit5 (default rtol `1e-10`, atol
`1e-12`). Focused generalized transition tests pass **48/48**, including
two-marker Poisson coefficients, channel aggregation, a separately assembled
81-state birth-death generator, and a seeded 3,000-path constant-rate
simulation comparison (absolute tolerance 0.04 for extinction mass). The
complete existing suite passed **9,337/9,337** in the final full rerun, after
the repeated-root `E_constant` / `g_constant` changes and all C1 tests.
Multi-marker coefficient integration supports callable continuous
rates; automatic piecewise marker-series composition remains outstanding and
is documented in `transition_laws.md`.

No mathematical discrepancy was found in the C1 transition equations across
these checks. The critical limit in the pasted brief is consistent with the
analytic PGF; `β=(1-ξ)(1-η)` is treated as an unmarked-process identity only,
not as a marked invariant. No specification equations were changed.

For transition cross-checks: constant matrix vs forward/backward ODE used
rtol `2e-10`, atol `2e-12`; piecewise composition vs small-step direct
integration used rtol `2e-7`, atol `2e-9`; multivariate Poisson coefficient
tests used rtol `2e-10`, atol `2e-12`. These are tested case tolerances, not
global error guarantees. The new dependency is OrdinaryDiffEq 7.x (resolved
7.8.1); package Julia compatibility now includes 1.13 in addition to 1.11
and 1.12.

## Parameter correspondence

The current single-founder PGF is

`G(z,w;s,t) = alpha_bd(w,s,t) + beta_bd(w,s,t) z / (1-gamma_bd(w,s,t)z)`.

This is exactly the specification's linear-fractional form under
`ξ = alpha_bd`, `β = beta_bd`, and `η = gamma_bd` (same marker and interval,
with `z` denoting the terminal population variable). The package's `ψ,r`
represent the single sampling channel in the specification when
`σ=ψ`, `r_j=r`; `ρ₀` is an additional terminal-sampling convention, not one of
these continuous-time coordinates. The equivalence is algebraic and supported
by existing generic PGF/ODE regression tests. It does **not** validate all
generalised marked-process claims.

## Critical birth-death diagnostic

For `ψ=0`, marker `w=1`, and `λ=μ=c>0`, the one-founder critical process has

`G(z;0,t) = 1 - (1-z)/(1 + c t (1-z))`,
so `ξ=η=ct/(1+ct)` and `β=(1+ct)^(-2)`.

Direct Julia evaluation of the existing `alpha_bd`, `beta_bd`, `gamma_bd`
returns `(0,1,0)` at elapsed times 0.1, 1 and 10. This is the identity PGF and
is incorrect. In `gamma_bd`, `Δ=0`, `x=Δt=0`, and both displayed numerator and
denominator vanish; denominator stabilization changes the zero denominator
to machine epsilon while the numerator remains zero. `beta_bd` then becomes
one. This is a **confirmed defect** for the public PGF transition and any
dependent calculation in this parameter regime. Existing tests do not catch
it; the complete current suite nevertheless passes.

The same formulas use a small-`x` expansion, but a probe at `λ=1`,
`μ=1+1e-8`, `ψ=0`, `t=1` returned the identity tuple, while a `1e-4`
perturbation returned plausible nontrivial values. This confirms a near-critical
stability defect as well. These checks were direct formula-vs-closed-form
diagnostics, not an independent ODE solver or simulation study. Fix and
independently validate only in a separately authorized implementation phase;
do not silently alter the provisional specification.

## Research-register mapping (R01–R18)

The table below records the historical C0 assessment. For current implementation
and validation status, see the [research result register](research_result_validation.md)
and the [acceptance checklists](acceptance_checklists.md).

Status key: **reuse** = matching repository capability exists; **partial** =
relevant components exist but do not implement the specification generally;
**new** = no matching implementation identified. “Derived” below describes
the document's mathematical status, not computational validation.

| ID | Specification result | Repository correspondence and evidence | C0 assessment |
|---|---|---|---|
| R01 | Classical birth-death laws | `src/pgf.jl`: constant-rate PGF coefficients, count PMFs and distribution helpers; `src/likelihood_constant.jl`: `E_constant`, `g_constant`. Repeated-root and near-critical limits have explicit regression checks. | Corrected; regression and full suite pass |
| R02 | Marked event generator | Existing simulator `src/simulation.jl` records birth, death, fossilised and removing samples; PGF supports one sampling mark/count. No general event/mark abstraction. | Partial |
| R03 | Kolmogorov equations | Constant-rate closed forms and finite-difference ODE regression checks in `test/runtests.jl`; no time-varying generalized solver. | Partial |
| R04 | Linear-fractional closure | Existing `(alpha,beta,gamma)` representation is `(ξ,β,η)`; generalized event-outcome model and constant/variable LF transitions are implemented. | C1 focused and full-suite checks pass within documented domain |
| R05 | Transition coefficients/composition | C1 adds generalized population coefficients, joint finite marker-count coefficients, and LF chronological composition. | C1 focused and full-suite checks pass within documented domain |
| R06 | Scheduled observation operators | No general binomial survey likelihood/update API identified. | New |
| R07 | Exact occurrence operators | Simulator logs occurrences; count PGFs cover some cumulative sample counts, not general event-density observation operators. | Partial |
| R08 | Combined likelihood construction | No composable interval/observation likelihood object. | New |
| R09 | Reconstructed lineage distributions | Existing constant-rate reconstructed PGF, count/sampling PMFs, effective rates and statistics. | Strong reuse, constant-rate only |
| R10 | Generalised reconstructed process | No time-varying/general scheduled-sampling reconstructed process. | New |
| R11 | Genealogy-compatible interval generator | `src/likelihood_constant.jl` scores a narrow constant-rate `TreeSim.Tree`; it is not the hidden-count kernel in the specification. | New core |
| R12 | Genealogical/complementary updates | Existing tree likelihood has tip/ancestor contributions; no general complementary scheduled/exact-event operators. | Partial |
| R13 | Rational forward closure | Existing PGF is rational in population variable; no general rational message representation across the specified operators. | Partial |
| R14 | Regular backward basis closure | None identified. | New |
| R15 | Forward-backward smoothing | No generic smoothing/message interface. | New |
| R16 | FFBS/BFFS | Analytical one-step FFBS/BFFS, non-cumulative schedule trajectories, latent scheduled and genealogy outcomes, finite/infinite support diagnostics, and hidden/total population path states are implemented. Validation includes Yule one-/two-time laws, heterogeneous survey joint CDFs, finite-state survey-removal enumeration, sampled-tip removal frequencies, impossible records, and lineage-shift checks. | Partial; wider mixed event-class joint laws and rare support/path cases remain. See [`overnight_development_progress.md`](overnight_development_progress.md#acceptance-checklist-packages-ai) and the R16 status records under `validation/`. |
| R17 | Conditional continuous-time simulation | Exact Yule and pure-death bridges, a linear birth-death endpoint Doob bridge with constant/piecewise/callable rates, and continuous trajectories with scheduled surveys and fixed or PGF-distributed initial populations are implemented; exact-time state-preserving occurrence records can be sampled when their mechanisms are explicitly supplied. Seeded intermediate-time comparisons agree with independent order-statistic laws and finite-state smoothing, including a scheduled survey before/after CDF check and callable-rate midpoint CDF check (160 paths, max error 0.0121, finite-state cutoff difference <7.4e-14); rare endpoint paths for pure-death (50→1) and constant birth-death (30→1, endpoint probability 1.1e-8); and a 100-path finite random-initial-law check; static hidden-source and reconstructed-source exact occurrences with sampled offspring-one outcomes, lineage consistency, and independently computed density/competing-hazard likelihoods; full `Pkg.test()` now passes 21,878 assertions. | Partial; unobserved or state-changing occurrence and genealogy path conditioning, rare-endpoint stress for callable rates and broader callable-rate regime checks remain. See [`overnight_development_progress.md`](overnight_development_progress.md#continued-work--r17-scheduled-survey-path-distribution). |
| R18 | Integrated numerical validation | Existing unit/regression suite and restricted TreePar validation notes/scripts; specification-wide validation is pending. | New program of work |

## Transition scripts

`src/transition.jl` and `src/transition_revised.jl` are standalone exploratory
scripts, are not included by `src/BDUtils.jl`, and define overlapping
top-level validation/analysis functions. Both depend on BDUtils names
(`reconstructed_gamma_bd`, `alpha_bd`, `beta_bd`, `gamma_bd`,
`unsampled_probability`, simulation/count queries); `transition.jl` also
asserts a helper identity. `transition_revised.jl` expands a joint transition
mass formula. They execute `run_transition_kernel_validation()` at file end,
with the first script running 100,000 replicates by default; including them is
therefore an expensive side-effectful validation run. They are not a package
API or test dependency. No current evidence establishes the revised formula's
validation status as independent or complete; treat both as exploratory,
unintegrated validation artifacts, not production code.

## Tree likelihood and genealogy conventions

- `TreeSim.Tree` uses forward node times. The existing likelihood takes
  `Tfinal=maximum(tree.time)` and evaluates node age as `τ=Tfinal-node.time`.
- It expects one structurally valid, reachable root and only `Root`, `Binary`,
  `SampledLeaf`, or `SampledUnary`; at least one sample is required.
- Its root term is `log(1-E(Tfinal))`; binary factors use `λ`; sampled tips
  combine removal and unsampled-descendant terms; sampled unary nodes use
  `ψ(1-r)`. `ψ=0` is rejected. These are package conventions, not proof of
  the specification's absolute genealogy density. Validation notes explicitly
  warn that TreePar uses different root, survival and `2λ` event conventions.
- `TreeSim.tree_from_eventlog` / `forest_from_eventlog` reconstruct observed
  sampled ancestry over `(tj,tk]`: samples at `tj` are excluded, at `tk`
  included; `Root` nodes are artificial at `tj`. Reconstructed extraction
  collapses child-only retained births; full extraction retains them as
  `UnsampledUnary`. Extraction is not the same as complete genealogy/event
  schedules or likelihood admissibility.
- New semantics must specify origin/root conditioning, labels and daughter
  assignment, empty-vs-missing genealogy, horizon, contemporaneous mass
  sampling, event-time density units, and coincident-event order before tree
  likelihood benchmarking.

## TreeSim schedules, utilities, solver

`BDEventLog` already retains chronologically sorted event times, event kinds,
lineage IDs and parent IDs (`src/parameters.jl`, `src/simulation.jl`). For
complete genealogy-derived event schedules, traverse the validated tree in
chronological order and emit node events: `Binary` branching, `SampledLeaf`
terminal sampling, `SampledUnary` sampled ancestor, with artificial `Root`
handled as a conditioning boundary. Keep both the original log and a
tree-derived schedule route for cross-checking; neither should infer unobserved
events from a pruned tree. Coincident-time ordering remains an open design
choice.

Reusable utilities include: hand-rolled truncated power-series arithmetic in
`src/pgf.jl` (`_series_add/mul/div/exp/sqrt` and PGF series extraction),
probability validation and count conventions in `src/parameters.jl`, direct
Gillespie simulation in `src/simulation.jl`, and TreeSim structural validation
and traversal in `src/treesim_bridge.jl` / TreeSim API. Avoid duplicating these
without first establishing where their domain-specific assumptions break.

No SciML ODE dependency is present. Recommendation for time-varying models:
use `OrdinaryDiffEq` (SciML) with an explicit, documented default suitable
for smooth nonstiff systems and user-selectable stiff solvers, and keep the
analytical constant-rate path independent. Before adding it, resolve the
Julia compat range: project currently says Julia 1.11/1.12 while this baseline
ran on Julia 1.13.3, a pre-existing dependency-policy discrepancy worth
addressing deliberately.

## C2d initial integration evidence (in progress)

`MechanismRole` now distinguishes `GenealogicalSampling`,
`ComplementarySampling`, and `DemographicEvent`. The old three-argument
mechanism constructor remains source-compatible and assigns
`ComplementarySampling`; role is separate from mark counts and observation
records. Where no explicit `genealogy_mechanisms` list is supplied, the
finite-state genealogy generator uses mechanisms tagged
`GenealogicalSampling`.

`treesim_genealogy_schedule` validates a supported single-root TreeSim tree,
requires explicit origin/horizon and branching/sampling rates, converts
binary/sample-leaf/sampled-unary nodes to branching/tip/ancestor schedule
events, and optionally appends terminal mass sampling only when its
probability is supplied. It reports `k0=1`, event times/counts, and keeps the
horizon independent of the last tree event. It reports event-ordered
pre/post lineage counts. Focused conversion and role tests pass **11/11**. The
final full suite (`julia --project -e 'using Pkg; Pkg.precompile(); using
BDUtils; include("test/runtests.jl")'`) passes **9,614/9,614** (11 C2d, 64
C2c, 20 finite-state foundation, 38 C2a, 32 C2b, 64 repeated-root, 48
generalized transitions, 9,337 existing core). Package precompilation and
loading passed.

The updated [`genealogy_conventions.md`](genealogy_conventions.md) defines an
oriented, labelled, ranked stem-origin event-time sample space and records the
PGF linearization, edge propagation, explicit branch/sample factors, and
conditioning/shape-measure distinctions. It transcribes the full legacy
expression and identifies its root and propagation terms as parameter-
dependent relative to that reference measure. This is a mathematical
reconciliation of conventions, not an implementation equivalence claim. No
empirical correction factor or public likelihood change has been made.

The computational validation follow-up adds elementary subtree likelihood
oracles for empty, removing-tip, retained-sample, terminal-mass, shared-birth,
sampled-ancestor/tip, pre-horizon-last-sample, and mixed continuous/mass cases.
It adds 36 propagation comparisons across constant, piecewise-constant and
callable rates, reconstructed counts 1–3, and cutoffs 20/40; an independent
backward-PGF finite-difference derivative and RK4/Simpson linearized integral
are compared with the finite-state interval operator. TreeSim generated
schedules are compared with explicit schedules and invalid origin/horizon,
mass probability, and unsupported unary-node cases are rejected. Automatically
and manually specified genealogies are combined with exact occurrences,
partial-removal count surveys, presence/absence surveys, and overlapping
cumulative windows; likelihoods and smoothed distributions agree to the
documented tolerances.

The complete command `julia --project -e "using Pkg; Pkg.precompile(); using
BDUtils; include(\"test/runtests.jl\")"` completed successfully: **9,679 / 9,679
tests passed**, including the new 76 C2d tests. `Pkg.precompile()` and package
loading completed successfully in the same process. These are computational
results only. Mathematical questions about general
TreeSim shape quotients and personal review of the time-inhomogeneous PGF
backward equation remain separated in `genealogy_conventions.md`.

## C2e adaptive truncation and integrated validation

`truncation_diagnostics` retains the fixed cutoff/likelihood-only interface
and now also compares full filter/smoother outputs. The full comparison
reports absolute log-likelihood difference, zero-extended conditional hidden
and total population PMF TV distances, absolute and relative conditional mean
and variance differences, quantile differences, and probability at the upper
population state. It evaluates common pre/post summaries at observation and
user query times. Exact count-state support remains `0:observed total`; the
separate population cutoff is a killed approximation. Impossible lower-cutoff
records remain visible and never count as a converged comparison.

`adaptive_finite_state_smooth` adds configurable initial/maximum cutoffs,
factor or callable growth, explicit tolerances, consecutive successful
comparisons, and `max_states`/`max_matrix_entries`. It returns all attempted
cutoffs, results, diagnostics, the largest successful result and status. The
new test verifies explicit state-cap non-convergence. The cumulative engine's
preflight matrix-entry cap is also honored. Default comparison tolerances are
absolute log likelihood `1e-6`, PMF TV `1e-5`, mean absolute/relative
`1e-4`, variance absolute/relative `1e-3`/`1e-4`, quantiles `(0.05, 0.5,
0.95)` at absolute difference `0`, and boundary mass `1e-4`. These settings
are empirical criteria only, not rigorous error guarantees. Genealogy-
compatible operators may be non-conservative; no missing row mass is
interpreted as discarded probability.

New C2e regression tests pass **15/15**. They cover metric exposure, supports,
fixed and adaptive comparisons, impossible cutoff handling, an example where
an identical log likelihood coexists with materially different moments/tails,
and explicit computational-limit status. Existing coverage remains for pure
birth/death, subcritical/critical/supercritical transition laws, propagation,
exact occurrences, scheduled removing and non-removing surveys, presence and
absence, genealogy-only and mixed genealogy/complementary records, overlapping
cumulative counts, callable time-varying rates, and direct finite-state
enumeration. These regression groups are not all rerun as separate independent
analytical truth checks by the C2e tests.

Seven reproducible integrated reference datasets are preserved in
[`C2E_REFERENCE_DATASETS.md`](../../test/generalized/C2E_REFERENCE_DATASETS.md),
with executable model/record definitions and serialized cutoff-40 smoothed
hidden-state PMFs. Cutoff-40 log likelihoods are respectively `-3.3077903707`,
`-0.6347632986`, `-0.7814878313`, `-3.3211968550`, `-5.5835075854`,
`-3.9634317443`, and `-2.2740421950`. These references are Float64 results;
same-backend reproduction uses approximately `2e-8` likelihood and PMF
tolerances. Subsequent backends must additionally check that tree/occurrence
density measures match.

The full direct test command passed after C2e additions: **9,703/9,703**
tests (including 24 C2e checks). Package precompilation passed in the final
run. `git diff --check` is to be rerun on the final documentation/fixture
state. Remaining verification includes personal
review of the time-inhomogeneous PGF derivation, general TreeSim shape-quotient
equivalence, absolute genealogy density conventions, and broader exact
analytical comparisons across the integrated matrix. Do not modify the legacy
genealogy likelihood or its documented tree reference measure.


## Final C3a verification

`Pkg.precompile()` and `using BDUtils` succeed. The complete direct test command
passes **9,839/9,839** tests, including 136 C3a primitive/validation checks.
`git diff --check` passes. No C3b or later implementation was started.

The LF coefficient policy distinguishes normalized probability PGFs,
subprobability PGFs, automatic validation (normalized or subprobability), and
explicit signed weighted coefficients. Automatic mode requires finite
`ξ,β,η ≥ 0`, `η < 1`, and total mass no greater than one; probability mode
also requires mass one. Weighted mode uses signed integer powers and does not
clip coefficients. This policy applies to coefficient extraction; `evaluate`
remains a general scalar rational evaluation and raises at exact poles.

## C3b occurrence recovery verification

After the occurrence correction, the full command
`julia --project -e 'using BDUtils; include("test/runtests.jl")'` passed
**9,957/9,957** tests. The focused C3b occurrence/interval testset passed
**118/118** checks, including the polynomial oracle, finite-state coefficient
agreement, and geometric/negative-binomial cutoff comparisons at 40/80/160.
`Pkg.precompile()` and `using BDUtils` succeeded, and `git diff --check`
passed. This verifies the complementary occurrence discrepancy only; it does
not mark C3b complete.

## C3b.2–C3b.5 interval and observation progress

`positive_apply_interval(f, model, s, t; ...)` obtains population LF
transitions from `transition_piecewise`. With `genealogy=true`, it constructs
the compatible quadratic using the same convention as
`finite_state_interval_generator`: total per-capita hazard enters `γ`, selected
genealogy mechanisms supply no compatible hidden transitions, and unselected
offspring-2/offspring-0 outcomes supply hidden birth/death rates. An invalid or
nonzero `genealogy_k` with `genealogy=false` is rejected. `genealogy=true,k=0`
covers observed empty genealogy; false covers missing genealogy and marginalizes
all mechanisms.

The interval testset compares constant-rate LF values, piecewise chronological
composition, callable-rate transition ODEs, and finite-state interval
propagators. It covers zero rates and duration, pure birth, pure death,
critical/near-critical rates, `k=0,1,2,5`, point-mass, geometric and
negative-binomial inputs, log-scale preservation, and missing versus
observed-empty genealogy. Tolerances are `2e-10`/`2e-12` for constant-rate
scalar identities, `2e-9` for composition, `3e-9` for callable scalar
evaluation, and `3e-5`/`2e-8` for finite-state coefficient comparison at
cutoff 45/60. The latter is an empirical comparison, not a bound.

Scheduled exact count/range, imperfect detection, removal outcomes, absence,
presence and unconditional surveys now use derivative/positive affine
constructions. Genealogical branching, tips, ancestors and terminal sampling
are integrated in the positive adapter. The focused scheduled testset passes
543/543 comparisons and the genealogical point testset passes 12/12. The
finite-state matrices use independent event enumeration. For terminal
sampling, the reference kernel is diagonal/backward, so the check sums its
diagonal likelihood against the positive terminal evaluation.

The persistent full verification command
`julia --project -e 'using Pkg; Pkg.precompile(); using BDUtils; include("test/runtests.jl")'`
completed with exit code 0 and **10,772/10,772** tests. Log:
[`c3b-core-20261215-132204.log`](../../validation/c3b-core-20261215-132204.log);
status/exit record:
[`c3b-core-20261215-132204.status.txt`](../../validation/c3b-core-20261215-132204.status.txt).
`git diff --check` passed. This is milestone evidence only. Lower-threshold
positive closure, cumulative marker propagation and integrated analytical
filtering remain incomplete; C3 is not complete.

## Analytical recovery evidence (ongoing)

The independent finite-state observation matrices were used to test the
analytical backward adjoints across 2,669 combinations. The five
non-cumulative C2e cases were compared at every query boundary and both sides
of observations, including likelihoods, forward and backward message values,
smoothed population coefficients, moments, and quantiles; the extended
cutoff-20/40 comparison passed 1,594 checks in `analytical-c2e-big.log`.
One 1,100-event absence benchmark validates forward and backward scaling; it
is not a general stability guarantee. See the recovery progress checklist for
commands, recorded results, source revision caveats and remaining work.

The local fixture assessment (`validation/analytical_recovery_assessment.jl`,
Julia 1.13.3) now warms each call, then records the minimum elapsed time and
allocation count over three steady-state calls. On the current host the five
analytical fixture smoother calls took 0.0118–0.134 s and allocated 9.1–112
MB per call; extracting hidden coefficients 0–10 at all query times took
0.0277–0.349 s and allocated 30.6–365 MB. Forward graphs reached 3,938 nodes,
depth 29 and resolvent multiplicity 182; backward messages had at most two
basis components and derivative order two. Maximum log-likelihood difference
from cutoff 40 was 1.73e-14 and maximum partial TV over states 0–15 was
5.07e-15. The earlier compilation-inclusive assessment remains in
`analytical-assessment-final.log`; the warmed figures are recorded in
`overnight-resource-assessment-20261216.status.txt`.

The same warmed script measures the two cumulative finite-state references at
cutoffs 20/40/80. The overlapping-count fixture took 0.0029/0.021/0.062 s and
allocated 2.6/8.3/29.4 MB; the time-varying fixture took 0.221/0.821/4.26 s
and allocated 193/565/2,253 MB. These are per-call Julia allocation totals,
not peak resident memory, and cumulative analytical inference is not compared
because no cumulative analytical smoother exists yet. The measurements are
machine-specific fixture evidence, not general complexity guarantees.

A separate process-level run uses PowerShell/WMI `PeakWorkingSetSize` for each
cumulative fixture/cutoff in an isolated Julia process; the peak includes
startup and package loading. Peaks were 0.988/1.005/1.009 GB for overlapping
counts and 1.036/1.054/1.376 GB for the time-varying fixture at cutoffs
20/40/80. The report and reproducible launcher are
[`overnight_peak_working_set-20261216.status.txt`](../../validation/overnight_peak_working_set-20261216.status.txt)
and [`measure_cumulative_peak_working_set.ps1`](../../validation/measure_cumulative_peak_working_set.ps1).
These process peaks include Julia's runtime/precompile footprint and should
not be read as marginal algorithm memory.

The updated assessment in `analytical-assessment-final.log` measured a maximum
absolute-term cancellation ratio of one in four fixtures. In the
scheduled-count/presence fixture the diagnostic reaches infinity at an exactly
zero signed backward value, so a relative cancellation ratio is undefined
there; this is not evidence of a finite relative error bound. Log scales and
BigFloat basis parameters extend the representable dynamic range, but signed
cancellation can still require more precision than the default.

The extended five-fixture test (`analytical-c2e-fulltv.log`) passed 1,642
checks, including pre/post whole-distribution TV upper bounds formed from
states 0–20 and both tail masses. The acceptance threshold is `1e-5`; this is
an empirical fixture comparison to the cutoff-40 reference, not a general
truncation or floating-point error guarantee.

The expanded final comparison uses cutoff 80 for backward likelihoods at
states 0–20, and checks cutoff 60 against 80 at each such state. Cutoff 40 was
not adequate for backward messages started near state 20: the observed
boundary bias reached about `2.4e-4` in an occurrence fixture. With the larger
cutoffs the complete expanded fixture test passed 4,138 comparisons, including
separate forward-filtered and smoothed TV bounds (`analytical-c2e-converged.log`).

## C3c/C3d positive cumulative forward milestone

`positive_marker_lf_compose` composes positive rational population-PGF
expressions with finite multivariate marker-valued LF transitions. Source
resolvents use the exact bounded expansion around the zero-marker LF
transition; genealogy-compatible derivative factors can be applied in the
same marker algebra. `positive_marker_apply_interval` maps cumulative-window
mechanism/outcome selectors to active marker increments, and
`positive_cumulative_forward_filter` composes intervals, exact count selection
at window closures, and coefficientwise scheduled survey operators. Marker
support is exact; population PGFs have no artificial cutoff. The driver
supports scheduled branching, tip, ancestor and terminal genealogy point
operators and updates the lineage count after branching/tip events. Point
events tied to active mechanism windows increment those markers according to
the realized offspring outcome. It also supports complementary exact
occurrences whose mechanism outcomes encode removal as offspring 0 and
retention as offspring 1, incrementing matching active windows per outcome.
A lineage-changing schedule with branching and a sampled tip was compared to
an independent augmented finite-state smoother; its likelihood and final
hidden-population PMF pass within `2e-8`. Point-transition marker identities
and schedule validation are included in the 42-check genealogy testset and
the 353-check marker suite. Cumulative backward messages and smoothing, and
non-complementary exact occurrence variants, are not implemented.

Independent augmented finite-state checks compare the overlapping sample and
birth count fixture's log likelihood and final hidden-population PMF within
`3e-8`, the callable-sampling/piecewise-birth cumulative fixture with an
intervening presence survey within `2e-7`, and an exact complementary
occurrence likelihood and final PMF within `2e-9`. One- and two-marker interval
coefficients, resolvent source messages, pre-existing marker offsets,
genealogy derivative factors, and automatic piecewise-rate splitting also
have focused tests. See the overnight development progress register for the
latest full-suite and focused counts. These tests validate the implemented
forward domain only; they do not establish cumulative backward/smoothing
correctness or a computational speed advantage.

## Cumulative exact demographic occurrence outcomes

The positive cumulative point operator now accepts hidden-source occurrences
with offspring classes 0, 1 and 2, applying `M′(z)`, `zM′(z)` and
`z²M′(z)` respectively before multiplying by the outcome rate. Removal status
filters offspring 0 separately from retained classes; active count windows
use the exact outcome index for each increment. Reconstructed offspring-2
births add one hidden individual and use the ordered `2k` side-branch rate,
with the corresponding independent augmented finite-state operator updated
to the same convention.

Birth and death schedule fixtures condition on one point event and one exact
cumulative count. Log likelihood and the full final hidden-population PMF
agree with `finite_state_cumulative_smooth` within `2e-9` for both event
classes. A direct reconstructed side-branch birth operator agrees with the
independent finite-state point matrix to `1e-14`. The focused additions
contribute 47 assertions. Other occurrence source/outcome combinations and
cumulative backward recursion/smoothing remain unsupported.

## Forward marker activation and extraction

`positive_marker_activate` adds a bounded marker coordinate initialized at
zero. The cumulative schedule now activates each window at its start and
extracts its exact observed coefficient at closure, removing that coordinate
from intermediate messages. `history_active_windows` identifies the original
window indices represented by each compact history message; the final message
reconstructs the previous full coordinate shape for compatibility. A
two-window nonoverlap schedule with a gap before activation has exact
likelihood `0.18*exp(-0.42)` for a static population of two with per-individual
event rate `0.3`; the check passes within `2e-10` and asserts intermediate
dimensions at start, stop/start and closure. This reduces the active marker
algebra dimension; a broad runtime or peak-memory benefit has not yet been
measured. Backward activation/extraction adjoints remain open.

## C3c exact backward likelihood for state-preserving counts

`backward_linear_event_count(rate, duration, count)` evaluates the exact
backward likelihood when each individual produces counted offspring-1 events
at a constant rate and population is otherwise fixed. With
`x = rate*duration`, the likelihood at population `n` is
`exp(-xn)(xn)^count/count!`. Expanding `n^count` into falling factorials
`n^(underline(j))` gives derivative-basis coefficients
`S(count,j) x^count exp(-xj)/count!` at node `u=exp(-x)`, where `S` is a
Stirling number of the second kind. The implementation uses BigFloat
coefficients and does not truncate population support. Its 71 focused checks
compare counts 0–4 and populations 0–12 against an independently enumerated
augmented finite-state generator, and cover zero-rate, zero-duration and
invalid-argument cases. This base case is not a general marked interval
adjoint or a complete cumulative backward filter.

### R16/R17 follow-up: lineage and monitored occurrence paths

R16 now checks the joint sampled-tip law in both directions and reports
post-event lineage counts consistently. R17 implements fixed-lineage
weighted bridges and explicit genealogy schedules, plus monitored
offspring-zero/one complementary occurrences. Their no-event hazards are
included even with no reconstructed lineages. Independent matrix-exponential,
genealogy operator and static occurrence checks are recorded in
[the focused status](../../validation/lineage-and-monitored-occurrence-20261216.status.txt).
Both requirements remain partial: broader rare callable-rate and mixed-schedule
validation is outstanding.

### C4/D follow-up: functional adjoints and cumulative bridges

The analytical smoother now evaluates backward messages by composing
linear marked PGF operators in reverse dual order. It handles overlapping
windows, scheduled surveys and occurrences, and reconstructed genealogy.
It exposes joint population/count and allocation probabilities without a
population cutoff. Boundary-state BFFS and continuous count/population jumps
are implemented in the domains described in [the interface](cumulative_smoothing.md).
The backward representation can grow substantially; it is not a compact
derivative-basis implementation. Continuous scheduled/genealogy paths remain
outstanding. Focused results: [179 checks](../../validation/cumulative-functional-smoothing-20261216.status.txt).

### C3/C4 and threshold follow-up

The marked derivative-basis backward recursion now uses finite Taylor jets
of G(u+x,w) and G_z(u+x,w)^k. Count activation, extraction, and point
operators are reversed in remaining-budget coordinates. The derivative
and functional smoothers agree in focused tests and both C2e cumulative
fixtures. Threshold surveys use saturated positive detection buckets;
known-removal thresholds first differentiate the PGF and normalize the
remaining detection probabilities. Backward threshold subtraction uses
precision selected from the detection probability.

See [focused validation](../../validation/cumulative-backward-threshold-20261216.status.txt)
and [benchmark measurements](../../validation/cumulative-smoothing-benchmark-20261216.status.txt).

## Overnight validation evidence

The [consolidated report](aim1_consolidated_report.md) and
[internal mathematical review](mathematical_review.md) distinguish checked
computational cases from outstanding independent proof and novelty review.
The [final regression status](../../validation/final-verification-2ca4286-20261216.status.txt)
records the tested checkpoint.
