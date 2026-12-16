# Continuous conditional simulation (R17)

`birth_death_endpoint_bridge_sample` simulates a continuous-time linear birth–death path conditioned on fixed initial and terminal hidden populations. It uses analytical linear-fractional transition probabilities in the Doob likelihood ratios and inverts conditional no-jump survival by bisection. Birth and death rates may be constant, piecewise constant, or callable. Returned diagnostics include the largest time bracket, bisection count, survival correction and rate kinds. Zero-probability endpoints, unresolved time precision, exhausted inversion limits and event limits fail explicitly.

`analytical_birth_death_trajectory_sample` adds supported scheduled survey observations and requested query times. It bridges between observation/query boundaries and samples compatible latent survey outcomes. The initial hidden population can be either a fixed integer or a `PositiveForwardLikelihood` PGF. For a PGF initial law, the origin state is sampled from the smoothed origin distribution conditional on all observations and the terminal likelihood.

For a random initial law, `max_initial_population` bounds coefficient extraction at the origin. `max_next` bounds interval endpoint extraction. Both use `tail_tolerance`; if omitted posterior mass is nonzero, sampling fails unless `allow_approximation=true`, and returned diagnostics expose the bound and approximation flag. These extraction controls affect sampling only; analytical likelihood propagation remains untruncated.

Example with a finite initial law supported on populations 1 and 3:

```julia
initial = positive_forward(positive_sum(
    positive_monomial(0.4, 1), positive_monomial(0.6, 3)))
path = analytical_birth_death_trajectory_sample(
    MersenneTwister(2026), 0.6, 0.3, initial,
    LikelihoodObservation[], 1.0)
```

Validation includes pure-birth and pure-death order-statistic laws; constant, piecewise and callable birth–death endpoint bridges; finite-state midpoint comparisons, including 160 callable-rate paths with maximum CDF error 0.0121 and reference cutoff agreement within 7.4e-14; a scheduled survey trajectory comparison before and after the survey; and rare endpoint checks for pure death (50→1, endpoint probability about `1.4e-13`) and constant birth–death (30→1, endpoint probability `1.1008e-8`). A seeded finite initial PGF test samples 100 static trajectories and checks support, empirical frequency, exact zero extraction tail and a single terminal record.

The continuous trajectory API currently supports finite-count, survey, unrecorded-survey, presence, absence and threshold observations for a linear birth–death process with fixed or random initial population. It also supports exact-time occurrence observations when the caller supplies an unmarked `ComplementarySampling` mechanism whose outcomes are all offspring one; this state-preserving event contributes its observed density and is sampled in `latent_outcomes` without changing hidden population or reconstructed lineage count. For `k>0`, the genealogy-surveillance competing-hazard convention is retained across the interval. State-changing occurrence paths, unobserved occurrence-event histories, genealogical event paths, cumulative-count conditioning, general multi-mechanism branching paths, and rare endpoints with callable rates remain unsupported. The discrete analytical FFBS/BFFS trajectory samplers support a wider set of exact-time occurrence and genealogy observations; that does not imply continuous-time path support for those records.
