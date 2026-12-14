# Phase C2b filtering and smoothing examples

These examples use the independent finite-state backend. They report a
likelihood, normalized forward filters before and after observations, and
smoothed hidden/total-population PMFs. Increase `nmax` and compare the results
when the chosen model places material mass near the cutoff.

## Population reconstruction without genealogy

```julia
using BDUtils

out(k, p, mark) = BranchingOutcome(k, p, [mark])
birth = MarkedBranchingMechanism(:birth, 0.45, [out(2, 1.0, 0)])
death = MarkedBranchingMechanism(:death, 0.12, [out(0, 1.0, 0)])
reports = MarkedBranchingMechanism(:reports, 0.10,
    [out(0, 0.25, 1), out(1, 0.75, 1)])
model = GeneralizedBDModel([birth, death, reports], 1)

nmax = 30
initial = zeros(nmax + 1)
initial[2] = 1.0 # one individual at process origin 0
observations = [
    LikelihoodObservation(0.35, :occurrence; mechanism=:reports,
        source=:hidden, removal=:unknown),
    LikelihoodObservation(0.60, :count; lower=1, upper=2,
        detection=0.7, removal_probability=0.2),
    LikelihoodObservation(0.85, :presence; value=true,
        detection=0.5, removal_probability=0.0),
]

fit = finite_state_smooth(model, initial, observations, 1.0, nmax;
    origin=0.0, query_times=[0.0, 0.35, 0.60, 0.75, 0.85, 1.0],
    reltol=1e-10, abstol=1e-12)
println("log likelihood = ", fit.loglik)
for t in (0.35, 0.60, 0.75, 0.85, 1.0)
    println("time = ", t)
    println("  forward pre  = ", fit.forward[t].pre.vector)
    println("  forward post = ", fit.forward[t].post.vector)
    println("  smoothed pre = ", fit.smoothed[t].pre.total_pmf)
    println("  smoothed post= ", fit.smoothed[t].post.total_pmf)
end
```

## Reconstruction conditional on a manual genealogy

```julia
using BDUtils

birth = MarkedBranchingMechanism(:birth, 0.30, [BranchingOutcome(2, 1.0)])
death = MarkedBranchingMechanism(:death, 0.10, [BranchingOutcome(0, 1.0)])
fossils = MarkedBranchingMechanism(:fossils, 0.08,
    [BranchingOutcome(0, 0.4), BranchingOutcome(1, 0.6)])
reports = MarkedBranchingMechanism(:reports, 0.05,
    [BranchingOutcome(0, 0.3), BranchingOutcome(1, 0.7)])
model = GeneralizedBDModel([birth, death, fossils, reports], 0)

genealogy = GenealogySchedule([
    LikelihoodObservation(0.30, :branching; branching_rate=0.30),
    LikelihoodObservation(0.80, :tip; sampling_rate=0.08,
        removal_probability=0.4),
])
observations = [
    LikelihoodObservation(0.55, :occurrence; mechanism=:reports,
        source=:hidden, removal=:unknown),
    LikelihoodObservation(0.65, :count; lower=0, upper=1,
        detection=0.4, removal_probability=0.2),
    LikelihoodObservation(1.0, :terminal; sampling_probability=0.35),
]

nmax = 20
initial = zeros(nmax + 1)
initial[1] = 1.0 # zero hidden individuals and one reconstructed founder
fit = finite_state_smooth(model, initial, observations, 1.0, nmax;
    k0=1, genealogy, genealogy_mechanisms=[:fossils],
    query_times=[0.0, 0.30, 0.55, 0.65, 0.80, 0.90, 1.0],
    reltol=1e-10, abstol=1e-12)
println("log likelihood = ", fit.loglik)
for t in (0.30, 0.55, 0.65, 0.80, 0.90, 1.0)
    println("time = ", t, ", k = ", fit.forward[t].post.k)
    println("  forward = ", fit.forward[t].post.vector)
    println("  smoothed hidden = ", fit.smoothed[t].post.hidden_pmf)
    println("  smoothed total  = ", fit.smoothed[t].post.total_pmf)
end
```

For genealogy-compatible intervals, all mechanism rates contribute to the
competing-event diagonal. By default, offspring-2 outcomes contribute to the
birth term and offspring-0 outcomes to the death term. Pass
`genealogy_mechanisms` to exclude genealogical sampling channels from those
population birth/death terms while retaining their hazards in the diagonal.
This explicit classification is necessary because `GeneralizedBDModel`
describes offspring outcomes but does not label their biological roles.
