# Analytical cumulative smoothing and bridges

## Current scope

Functional and derivative backward backends support cumulative windows and
their smoothing and boundary sampling. Continuous bridges support compatible
population/count changes, scheduled records and genealogy events. See the
[positive divided backend](positive_divided_differences.md) for its separate
experimental domain. The historical description below records the original
functional construction.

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

## Derivative-basis backward recursion

Set `backward_backend=:derivative` to use the compact marked backward
recursion. Its messages are keyed by remaining counts, the complement of the
forward accumulated counts. At closure the remaining count is zero; at
activation the future budget must equal the reported count.

For a future basis term `∂_u^j u^n`, a marked LF transition G and fixed
lineage count k, the pullback is obtained from

    j! [w^d x^j] G_z(u+x,w)^k G(u+x,w)^i.

Write a=G(u,0) and D=G(u+x,w)-a. The nilpotent expansion
`G^i = Σ_l (i)_l a^(i-l) D^l/l!` terminates at the total
marker and x order. Thus each coefficient is again a finite sum of
derivative-basis terms at node a. Signed coefficients are retained.
The implementation also reverses outcome-specific point events and
window boundaries. The functional backend remains available for independent
comparison. Representation size can grow with the number of windows,
observations and derivative orders.

## Threshold surveys

The positive forward operator uses saturated detection buckets, including a
closed form for a population resolvent. With a known removal count d,
differentiate the PGF d times, weight by (pr)^d/d!, and apply the saturated
threshold to the remaining individuals with the appropriately normalized
detection probability. The backward operator uses an adaptive precision
signed difference of the unconditional survey and lower count events.
Both support known and unknown removals. Very large thresholds may require
substantial expression size and precision.

## Additional backward stress measurements

The [eight-case study](../../validation/cumulative-backward-stress-20261216.log)
compares derivative-backward likelihoods and population constraints with
finite-state smoothing for overlapping windows, varying rates and
heterogeneous scheduled observations. Populations range from 1 to 24 and
recorded counts from 0 to 3. The largest log-likelihood discrepancy was
6.94e-9. This approach avoids constructing a full forward expression for
these likelihood queries. General representation growth remains open.
