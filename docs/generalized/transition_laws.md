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
