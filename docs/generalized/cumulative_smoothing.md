# Analytical cumulative smoothing and bridges

`analytical_cumulative_smooth(model, initial, observations, windows, horizon)`
uses bounded marker coefficients and untruncated population PGFs. Windows
are half open. At a boundary the forward message is propagated, new
coordinates are activated at zero, point observations are applied, and
closing coordinates are selected at their reported totals. A forward
message is never conditioned on a future count before extraction.

The backward representation is the linear functional dual of these
operators: for a forward operator A and next functional B, the preceding
functional is M -> B(A(M)). Evaluating it on z^i at accumulated counts c
gives the likelihood of the remaining record from population i and remaining
budgets count-c. This avoids a population cutoff but can be expensive:
it composes the marked PGF operators rather than storing a compact
derivative basis. The evaluation cache stores queried population/count
pairs. `terminal_z` optionally weights the terminal population by z^i.

The result includes pre/post forward messages, backward functionals,
and smoothing functions for joint population/count probabilities,
population marginals and count allocations. Active counts use the order
in `active_pre` or `active_post`. The genealogy schedule and initial
lineage count are optional; compatible genealogy intervals use a
zero-bound cemetery marker to exclude incompatible events. Numerical LF
series use the supplied ODE tolerances.

`analytical_cumulative_bffs_sample(rng, result)` draws boundary population
and active-count skeletons using these functionals. Population extraction
has an explicit tail tolerance and requires opt-in for nonzero omitted mass.
It caches transition distributions on the result for repeated draws.

`analytical_cumulative_path_sample` additionally samples continuous
population-changing and count-only jumps for fixed starts with optional scheduled
point observations or reconstructed genealogy. The survival between jumps
is exp(-integral q_i) L_i,c(v)/L_i,c(t), where q_i includes events that
change the population or an active counter. Events that change neither are
marginalized. At a jump, outcome weights are the original rates multiplied
by the likelihood at the destination population and updated counts.
The sampler inverts survival by bisection and reports the largest bracket.
General scheduled observations, genealogy and exact point events are not
yet supported by this continuous path interface.
