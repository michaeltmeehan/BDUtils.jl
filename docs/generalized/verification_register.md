# Aim 1 verification register

Status snapshot for Phase C0, 14 December 2026. The mathematical source is
[`aim1_specification.tex`](../../aim1_specification.tex) (draft 0.1). The
specification itself says independent computational validation and personal
verification remain outstanding; this register keeps derivation status
separate from evidence obtained in this repository.

## Repository baseline

- Branch: `feature/generalised-sampling`, HEAD `d8ab05f` (`Reconcile dependencies with Julia 1.13.3`).
- Existing worktree additions: root `aim1_specification.tex` and
  `aim1_specification.pdf` were untracked before Phase C0; preserved unchanged.
- Julia: 1.13.3. `julia --project -e 'using Pkg; Pkg.test()'`: **pass**,
  9,337 / 9,337 tests (`BDUtils constant-rate core`).
- `docs/generalized/` did not exist at baseline. This phase adds only this
  register and `implementation_plan.md`.

## C1 implementation evidence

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
| R16 | FFBS/BFFS | Existing forward simulation is unconditioned; no message-based bridge sampler. | New |
| R17 | Conditional continuous-time simulation | `simulate_bd` is a direct forward Gillespie simulation; conditional CTMC bridges absent. | New |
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

