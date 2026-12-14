# Generalized marked transition laws

This C1 layer adds a single-type marked branching model and linear-fractional
transition PGFs. It does not add scheduled surveys, tree likelihoods, smoothing,
or conditional simulation. The canonical mathematical text is
[`aim1_specification.tex`](aim1_specification.tex); the R01–R05 evidence and
open discrepancies are tracked in [`verification_register.md`](verification_register.md).

## Supported model

`GeneralizedBDModel` contains per-capita `MarkedBranchingMechanism` values.
Each mechanism has a non-negative constant or callable deterministic rate and
a finite distribution over offspring counts 0, 1, or 2. Every outcome carries
integer counts for each labelled marker. Outcome probabilities must sum to
one. Thus death, birth, retained/removing sampling, and recorded/unrecorded
demographic events are represented by outcomes rather than mechanism-specific
PGF equations. Marker variables weight recorded occurrences; use marker 1 to
marginalize that mechanism and 0 to require no recorded occurrence.

`PiecewiseConstantRate(breakpoints, values)` is right-continuous: the value
after a breakpoint applies at the breakpoint. Arbitrary deterministic rates
are callable functions of forward time. Rates are checked finite and
non-negative whenever evaluated. This does not prove non-explosion for an
arbitrary callable rate; that remains a model precondition.

`marked_quadratic(model,t,markers)` constructs
`(θ₂,θ₁,θ₀)` from the event definition
`Q(z)=Σₑ aₑ(Fₑ(z)-z)`. `LFTransition(ξ,β,η)` evaluates
`ξ+βz/(1-ηz)`, its z derivative, and finite transition coefficients.
Transitions can be computed by a constant fundamental matrix, forward
parameter ODE, backward-in-start-time ODE, or piecewise ODE composition.
ODE defaults are Tsit5 with relative tolerance 1e-10 and absolute tolerance
1e-12. Users may pass another OrdinaryDiffEq algorithm and solver keywords.
Failed solves, non-finite states, poles, and singular normalizations raise
errors rather than being clipped.

Finite coefficient extraction returns a single population coefficient
`[z^n]G(z)^a`; `marked_transition_coefficient` also extracts a finite vector of
labelled count coefficients jointly from a truncated multivariate marker
series. Its state size grows as `3*prod(counts .+ 1)`, so large or numerous
count windows can become expensive. Count-series integration supports
continuous callable rates. Automatic piecewise marker-series composition is
not yet provided; ordinary LF transitions with piecewise rates use
`transition_piecewise`, which stops at known rate breakpoints.

## Worked time-varying example with two observation markers

The following model has a time-varying birth rate, a death rate, and two
labelled sampling channels. Each channel records one occurrence and removes
the sampled individual with its mechanism-specific probability.

```julia
using BDUtils

out(k, p, marks...) = BranchingOutcome(k, p, collect(Int, marks))
birth = MarkedBranchingMechanism(:birth, t -> 0.4 + 0.1t,
    [out(2, 1.0, 0, 0)])
death = MarkedBranchingMechanism(:death, 0.15,
    [out(0, 1.0, 0, 0)])
sample_a = MarkedBranchingMechanism(:sample_a, 0.2,
    [out(0, 0.3, 1, 0), out(1, 0.7, 1, 0)])
sample_b = MarkedBranchingMechanism(:sample_b, 0.1,
    [out(0, 0.8, 0, 1), out(1, 0.2, 0, 1)])
model = GeneralizedBDModel([birth, death, sample_a, sample_b], 2)

# w=(0.6, 0.25) weights the two recorded-event counts jointly.
tr = transition_ode(model, 0.0, 2.0; markers=[0.6, 0.25])
pgf = evaluate(tr, 0.8)
mean_terminal_population = derivative_z(tr, 1.0)
println((pgf, mean_terminal_population))

# Exact finite count coefficient for one A sample and zero B samples.
p = marked_transition_coefficient(model, 0.0, 2.0, 1, 1, [1, 0])
println(p)
```

The PGF is a weighted generating function when markers are below one, not a
normalized population probability law. The derivative at z=1 is likewise a
marker-weighted first moment. Set both markers to one to marginalize both
sampling histories. To obtain probabilities for specific finite recorded
counts, use `marked_transition_coefficient`; do not interpret the weighted
PGF itself as those probabilities.

## C2 finite-state reference foundation

`src/generalized/finite_state.jl` adds an independent computational reference
layer. `population_generator(model,t,nmax)` enumerates per-capita C1 event
outcomes into a truncated hidden-population CTMC. The state order is
`0:nmax`; distributions are columns and propagation is `exp(Q' Δt)`. Events
that leave the finite state range are omitted while their rate remains in the
diagonal, so this is a killed finite approximation. No probability clipping is
performed. Constant intervals use a dense matrix exponential after assembling
a sparse generator. Time-varying intervals are not yet integrated by this
reference layer.

`genealogy_generator(λ,μ,γ,k,imax)` separately assembles the specified
genealogy-compatible operator at fixed reconstructed count `k`. It is a
weight operator and need not conserve mass. The cutoff boundary removes
upward transitions; this omission is not a probability-loss estimate.

`LikelihoodObservation(time,kind; ...)` is the initial shared schedule record.
Supported kinds are `:occurrence`, `:count`, `:presence`, `:absence`,
`:threshold`, `:survey`, `:unrecorded_survey`, `:branching`, `:tip`,
`:ancestor`, and `:terminal`. `GenealogySchedule([])` means an observed empty
genealogy; `nothing` means missing genealogy. Observation times refer to a
post-propagation boundary, and same-time observations are applied in input
order. The horizon is explicit in `finite_state_filter`; observations outside
`[0,horizon]` are rejected. Current scheduled count weights implement binomial
detection, with optional known `removed_count` conditioning. Presence uses a
binomial detection model. Occurrence observations use the selected C1 event
rate and offspring outcomes to form event-time density weights. Genealogical
point kernels require explicit rates; they do not establish TreeSim root or
conditioning conventions.

`finite_state_filter` returns normalized hidden-population weights at the
horizon, a rescaled log-likelihood, and optional post-observation filters.
Impossible records return `-Inf` and an explicit flag.
`truncation_diagnostics` compares user-supplied cutoffs empirically and never
labels successive differences rigorous bounds. For full smoother results it
reports absolute log-likelihood differences, hidden and total PMF total
variation after zero-extending unequal supports, absolute and relative
conditional mean/variance differences, selected conditional quantile
differences, and upper-boundary state probabilities. Default tolerances are
log likelihood `1e-6`, PMF TV `1e-5`, mean absolute/relative `1e-4`, variance
absolute `1e-3` and relative `1e-4`, quantiles `(0.05, 0.5, 0.95)` with
absolute difference `0`, and boundary concentration `1e-4`. Observation and
query times are compared on pre/post sides where summaries exist at both
cutoffs. Impossible records or missing PMFs do not count as successful.
Count-coordinate support is exact `0:observed total`; population support is
approximate.

`adaptive_finite_state_smooth(run; initial_cutoff, max_cutoff, growth=2.0,
consecutive=2, ...)` repeatedly invokes a fixed-cutoff runner. `growth` may be
a factor greater than one or a function mapping one cutoff to the next. The
result reports every attempted cutoff, diagnostics, status and the largest
successfully evaluated result. Tolerances are configurable; `max_states` and
`max_matrix_entries` are checked before evaluation and passed to cumulative
runners. Hitting either limit or the maximum cutoff without the requested
number of successful comparisons returns an explicit non-convergence status.
This procedure gives empirical evidence, not a rigorous error guarantee.
Genealogy-compatible interval operators can have non-unit row sums; missing
row mass must not be read as discarded probability.

Seven integrated reference datasets and cutoff-40 smoothed hidden-population
PMFs are preserved in `test/generalized/c2e_reference_datasets.jl`,
`test/generalized/c2e_reference_pmfs.bin`, and
`test/generalized/C2E_REFERENCE_DATASETS.md` for later C3–C6 comparisons.

The initial finite-state foundation established propagation and a preliminary
schedule type. Observation classes and direct kernels are covered in C2a, and
the C2b section below adds filtering, smoothing, and time-varying propagation.
Augmented cumulative counters, full TreeSim conversion, and subsequent C2/C3+
work remain outside these subphases. No agreement with the existing
constant-rate tree likelihood or personal mathematical verification is
claimed.

### C2a observation operators

`observation_operator(model, obs, nmax; k=0)` returns a sparse matrix with
post-observation hidden population in rows and pre-observation hidden
population in columns. Forward and adjoint backward actions are
`apply_observation_forward(K,f) = K*f` and
`apply_observation_backward(K,b) = K'*b`. This is the preferred API for
observation outcomes; the earlier one-dimensional `observation_weights` helper
is retained for compatibility.

For a scheduled survey, each reconstructed lineage is enumerated as
unobserved (`1-p`) or detected and retained (`p(1-r)`). A detected removal of a
reconstructed lineage is excluded because it would erase a future genealogical
event. Each hidden individual is enumerated as undetected, detected/retained,
or detected/removed, with probabilities `1-p`, `p(1-r)`, and `pr`. Exact
counts, finite count intervals, thresholds, presence/absence, known removed
counts, and unrecorded surveys sum these elementary outcomes. With `k=0`, the
operator reduces to the population-based multinomial survey. Survey operators
are probabilities (or sub-probabilities when reconstructed removals are
incompatible), not event-time densities.

An exact occurrence is a density operator. It sums selected event-outcome
intensities over hidden individuals (`i × rate`) and reconstructed lineages
(`k × rate`). Hidden outcomes update hidden population by `K-1`; a reconstructed
event must retain one continuing lineage, while additional descendants enter
the hidden count. Unknown removal sums compatible removed and retained
outcomes; known status selects one. A `BranchingOutcome` mixture represents
partial removal directly. Genealogical branching, tip, sampled-ancestor and
terminal operators use the specified event-rate and mass-sampling factors.
Tip matrices may be rectangular because a retained tip moves one lineage from
the reconstructed count into the hidden count; the caller updates `k` from
the event type. Manual schedules are supported; TreeSim conversion is outside
this phase.

The C2a implementation is intentionally finite-support: outcomes above
`nmax` are omitted, and callers must inspect boundary mass or increase the
cutoff. The exact occurrence model assumes binary offspring outcomes and a
known continuing daughter for a reconstructed event; daughter-labeling and
absolute genealogy-density conventions remain unresolved. The C2b message
engine below composes these operators with interval propagation.

### C2b filtering and smoothing

`finite_state_smooth(model, initial, observations, horizon, nmax; ...)` is the
common forward/backward engine; `finite_state_filter` delegates to it and
retains its C2a entry point. `initial` is the hidden-population column vector
at `origin` (default 0), and `horizon` is the terminal observation boundary.
`k0` gives the reconstructed count. A missing genealogy is `genealogy=nothing`;
an explicit `GenealogySchedule([])` activates the genealogy-compatible
interval law even with no tree events. Genealogical event observations update
`k` as branching `+1`, tip `-1`, ancestor `0`. Same-time observations preserve
input order; observations supplied in the vector precede events appended from
the separate genealogy schedule.

For no genealogy, interval transitions use the population CTMC assembled by
`population_generator`. For a genealogy-conditioned interval, the finite
operator is the transpose of the fixed-`k` compatible event matrix. Its
`λ`, `μ`, and total hazard `γ` are built directly from event rates/outcomes.
All mechanism rates contribute to `γ`; by default offspring-2 outcomes
contribute to `λ` and offspring-0 outcomes to `μ`. Use
`genealogy_mechanisms` to identify sampling channels that must not be treated
as population births/deaths while their hazards remain in `γ`. This explicit
role mapping is required because the model type does not separately label
birth, death, and genealogy-sampling channels.

Constant intervals use matrix exponentials. Piecewise-constant rates are split
at their breakpoints and those times are included in the returned messages.
Callable rates use the SciML `Tsit5` matrix ODE with defaults `reltol=1e-9`,
`abstol=1e-11`; pass `rate_change_times` for known discontinuities in callable
rates. The process origin, observation times, rate boundaries, arbitrary
`query_times`, and horizon are distinct schedule points.

Forward and backward messages are normalized independently after each
interval/operator. Their accumulated `logscale` values are returned with each
pre/post boundary vector; `identity_by_time` reconstructs the total log
likelihood at both sides of every stored time. In `finite_state_smooth`,
`history` contains each observation's forward pre/post messages, log scales,
contribution, and backward pre/post messages. The legacy
`finite_state_filter.history` shape is retained, with detailed events in
`observation_history`. `smoothed[t].pre/post` contains normalized hidden
and total population PMFs (`N=k+I`), means, variances, quantiles, and equal-tail
credible interval functions. `terminal_likelihood` accepts any finite
non-negative vector and can also be represented by a terminal genealogical
sampling observation. Impossible records return `loglik=-Inf`, an explicit
`impossible` flag, and no smoothed PMFs. Negative numerical messages raise an
error; values are never clipped.

Finite-state intervals omit transitions beyond `nmax`; this is a killed
truncation. Rescaled forward filters are conditional on retained finite-state
mass, while the log likelihood includes the discarded mass. Successive cutoff
comparisons remain empirical, not rigorous error bounds. The backend uses
double precision. Core C2b analytic-reference tests use explicit tolerances from
`2e-12` to `2e-8` (depending on ODE integration); these are test tolerances,
not universal error bounds. Reproducible population-only and manual-genealogy
examples are in [`c2b_examples.md`](c2b_examples.md).

## Critical constant-rate boundary

The existing constant-rate helper now uses an analytic repeated-root limit.
For `λ=μ=c>0`, `ψ=0`, and `τ=t-s`, the correct coefficients are

```
ξ = η = cτ/(1+cτ)
β = 1/(1+cτ)^2
```

In particular, `ξ` is the extinction probability and is not zero. The
generalized matrix evaluator also handles a repeated eigenvalue through the
matrix exponential. Agreement of these paths is covered by C1 tests; the
full independent validation status is in the verification register.

## Cumulative-count finite-state reference (C2c)

`CumulativeCountObservation(:mechanism, start, stop, total)` constrains the
number of selected mechanism events in `[start, stop)`. Optional `outcomes`
selects offspring classes, while `outcome_indices` selects individual entries
from the mechanism's outcome list when multiple entries share an offspring
number. Without a selector, each event of the mechanism contributes one.
Several windows may overlap. For example:

```julia
model = GeneralizedBDModel([MarkedBranchingMechanism(:report, 0.4,
    [BranchingOutcome(1, 1.0, [0])])], 1)
window = CumulativeCountObservation(:report, 0.0, 2.0, 3)
result = finite_state_cumulative_smooth(model, [0.0, 1.0],
    LikelihoodObservation[], [window], 2.0, 1; query_times=[1.0])
result.smoothed[1.0].post.joint_pmf # population × accumulated-count PMF
```

Counter support is exactly `0:total`; the separate `nmax` population cutoff is
the killed finite-state approximation. `max_states` caps the product dimension
(default 2,000,000), and the preflight `max_matrix_entries` cap (default
25,000,000) bounds stored dense interval and observation operators. A
transition beyond a reported count has zero likelihood weight and is not
redistributed. Same-time observation/window-boundary ties are rejected.

The same engine accepts a manual genealogy schedule, with `k0` and explicit
`genealogy_mechanisms`. For example, this record observes one removing tip
inside a cumulative sample window and smooths while the window is unresolved:

```julia
sample = GeneralizedBDModel([MarkedBranchingMechanism(:sample, 0.3,
    [BranchingOutcome(0, 0.25, [1]), BranchingOutcome(1, 0.75, [1])])], 1)
window = CumulativeCountObservation(:sample, 0.0, 1.0, 1; outcomes=[0])
tip = LikelihoodObservation(0.5, :tip; sampling_rate=0.3,
    removal_probability=0.25, removal=:removed, mechanism=:sample)
record = finite_state_cumulative_smooth(sample, [1.0, 0.0],
    LikelihoodObservation[], [window], 1.0, 1; k0=1,
    genealogy=GenealogySchedule([tip]), genealogy_mechanisms=[:sample],
    query_times=[0.25, 0.75])
record.smoothed[0.25].post.joint_pmf
```

The competing-event diagonal retains the full `γ(k+i)` hazard. Compatible
birth, death, retained-occurrence, and removing-occurrence weights are
enumerated by offspring outcome; reconstructed removals are excluded. A
sampling mechanism listed in `genealogy_mechanisms` contributes compatible
interval transitions only while one of its count windows is active, while its
hazard remains in the diagonal outside those windows. Branching and tip events
change `k`; sampled ancestors do not. Terminal mass sampling acts on the joint
state without changing active counters. The returned `smoothed[t].pre/post`
entries include joint PMFs plus C2b hidden/total population PMFs, means,
variances, quantiles and credible intervals. `loglik` is on the log scale and
`identity_error` reports the largest cut-wise forward/backward discrepancy.

Offspring-class filters distinguish removal and retention. Outcome-index
filters also distinguish latent outcomes that share an offspring number for
continuous mechanism events. Genealogical point operators (`:tip`,
`:branching`, `:ancestor`) use their own rate/status specifications and reject
outcome-index filters. Observation/window-boundary ties are rejected.
Coincident point events, a point event with another observation, and
simultaneous removing surveys are rejected as ambiguous. Other coincident
non-removing surveys follow input order, with vector records before genealogy
schedule events.
