# Experimental positive divided differences

The backward basis is `Phi_j(i; u) = [u_0,...,u_j] x^i`.
It is the complete homogeneous polynomial of degree i−j, or zero for
i<j. Repeated nodes give the ordinary derivative divided by j!.
The recurrence in `divided_basis` uses addition and multiplication only.

Interval propagation applies the divided-difference product and chain rules
to g'(u)^k g(u)^i. The divided differences of the LF resolvent are
eta^j times the product of node resolvents times the complete homogeneous
polynomial of degree d−1 in those resolvents, for denominator power d>0.
Presence uses the positive node replacement identity from R22. Count
surveys extract a nonnegative polynomial in the detection marker; exact
occurrences use the product rule for x^offspring d(x^i)/dx.
Genealogy events and terminal sampling use their corresponding point kernels.
Known survey removals, survey ranges and thresholds are excluded here.

The marked interval routine expands each transformed node about its
zero-marker value. Its coefficient of degree q is obtained by duplicating
nodes q times and multiplying their marker increments. Joint coefficients
use truncated multivariate polynomial products. Remaining count budgets
are carried through overlapping windows; scheduled and exact point events
are applied before extracting window boundaries.

Pairing uses the upper bidiagonal Newton matrix with nodes on its diagonal
and ones on its superdiagonal. Evaluating the positive forward expression
on that matrix gives the desired divided difference in the top right entry.
The posterior PGF includes the scaling z^j for each order j. The samplers
compare a uniform draw against full analytical mass and fail at the
population extraction limit instead of normalising a truncated distribution.

The implementation expands terms explicitly. Limits on order, term count,
marker grid and work protect some operations; they do not bound all
intermediate allocations. Float64 LF integration introduces node and
coefficient errors. Tiny negative marker coefficients and boundary node
roundoff are projected within the documented code tolerances. Large
populations, nearly critical transitions and long schedules need independent
checks. The existing positive forward expression algebra provides R24;
its size can grow substantially.

The focused tests compare survey enumeration, derivative-basis updates,
marked transition coefficients, Poisson coefficients and overlapping
window backward messages. This is computational evidence, not a proof of
the general closure theorem or literature novelty.
