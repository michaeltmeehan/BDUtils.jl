# C2e finite-state reference datasets

These seven fixtures are reproducible inputs for future C3–C6 analytical
backend comparisons. The executable definitions and independent finite-state
runner are in `c2e_reference_datasets.jl`; normalized smoothed hidden-state
PMFs at cutoff 40 are serialized in `c2e_reference_pmfs.bin`. The binary is a
Julia `Serialization` payload and should be loaded only with Julia.

All models start with one hidden individual, end at time 1, and use the
independent finite-state generator and directly enumerated observation
operators. Population cutoff comparisons use `[20, 40, 80]`; their stored
reference snapshot is cutoff 40. Default empirical tolerances are absolute
log likelihood `1e-6`, PMF total variation `1e-5`, absolute/relative means
`1e-4`, absolute/relative variances `1e-3`/`1e-4`, quantiles `(0.05, 0.5,
0.95)` with absolute difference `0`, and boundary concentration `1e-4`.
These are acceptance settings for comparisons, not guaranteed error bounds.

| Dataset | Record and evaluation times | Cutoff 40 log likelihood |
|---|---|---:|
| `population_occurrences` | Two exact complementary occurrences at 0.4 and 0.8; query 0.2, 0.4, 0.7, 0.8, 1.0 | -3.30779037071908 |
| `scheduled_counts_presence` | Count 1 at 0.35 (`p=0.7`), presence at 0.75 (`p=0.8`); query 0.2, 0.35, 0.6, 0.75, 1.0 | -0.634763298649668 |
| `combined_partial_removal` | Count 1 at 0.5 (`p=0.8`), known zero removals (`r=0.35`); query 0.25, 0.5, 0.75, 1.0 | -0.7814878313250284 |
| `reconstructed_genealogy` | Branching at 0.4 and retained tip at 0.7; query 0.2, 0.4, 0.6, 0.7, 1.0 | -3.321196855035198 |
| `genealogy_complementary` | Same genealogy plus a removed exact occurrence at 0.55; query 0.2, 0.4, 0.55, 0.7, 1.0 | -5.583507585359795 |
| `overlapping_cumulative_counts` | One sample in `[0,0.7)` and one birth in `[0.25,1)`; query 0.2, 0.25, 0.5, 0.7, 0.85, 1.0 | -3.963431744251354 |
| `time_varying_rates` | Birth rate changes 0.2→0.45 at 0.5, callable sample rate `0.1+0.1t`, presence at 0.6, one sample in `[0,1)`; query 0.25, 0.5, 0.6, 0.8, 1.0 | -2.274042195 |

The complete model, mechanism outcome probabilities, removal semantics and
observation record are defined in the Julia fixture file. All seven fixtures
are exercised by `analytical_c2e.jl`: the five non-cumulative fixtures compare
the analytical backend with the independent finite-state reference, while the
two cumulative fixtures check the independent reference likelihood anchors and
smoothed PMF convergence across population cutoffs 20, 40 and 80. The latter
checks do not substitute for an analytical cumulative backend comparison.
The PMF artifact
stores `Dict{Symbol,Dict{Float64,Vector{Float64}}}` keyed by dataset and
evaluation time. Likelihood snapshots were generated on Julia 1.13.3 in
Float64; compare with approximately `2e-8` absolute likelihood tolerance and
`2e-8` elementwise PMF tolerance for same-backend reproduction. Cross-backend
acceptance should use the empirical convergence metrics above and should
separately check observation density conventions.
