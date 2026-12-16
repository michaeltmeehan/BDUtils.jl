# Experimental positive matrix realizations

The auxiliary representation is L_i = a' T^i b with entrywise nonnegative
components and spectral radius at most one. It need not be stochastic.
The constructor checks the radius numerically for nontriangular matrices;
this is not a certified spectral bound for ill-conditioned inputs.

## Operations

Interval propagation replaces T by g(T) and a by (g'(T)^k)' a. The resolvent is
computed by a linear solve. The independent Float64 Riccati ODE integrates
G' = theta2 G² + theta1 G + theta0 I and the derivative vector operator
D' = (2 theta2 G + theta1 I) D backward in start time. It is intended for
small matrices and ordinary compatible intervals.

Point updates implement genealogy, complementary occurrences with removal
status, terminal sampling, scheduled counts and known removals, ranges,
presence, absence and thresholds. Reporting uses substochastic matrices
for detection and nondetection, processing reconstructed individuals before
hidden individuals. An unordered report requires order invariant acceptance;
commuting reporting matrices suffice. Arbitrary reporting errors are not
covered. Single marked intervals use a block coefficient lift. General
overlapping matrix valued marker propagation remains provisional.

Positive forward expression conversion uses block sums and coefficient
convolution. The resulting dimension can be much larger than the expression.
Smoothing pairs the two coefficient realizations through their Kronecker
product. The resolvent sum requires a subcritical product. Phase sampling
uses the positive potential vector and samples absorption steps; it rejects
noncriticality violations and stops with an error at the step limit. FFBS and
BFFS construct the corresponding conditional weight realizations first.
Unproductive zero-potential phases are discarded; a summable sequence with
a noncontractive unreduced realization may still be rejected.

## Growth and limits

For independent static nonremoving presence surveys with miss probabilities
q_j, L_i = product_j(1-q_j^i). Expanding over subsets yields 2^P poles
when all subset products are distinct. The generating function of a
d-dimensional realization has denominator dividing det(I-xT), so at least
2^P dimensions are necessary in this example, even with signed matrices.
For identical q the expansion has only P+1 distinct bases. The naive positive
presence construction doubles dimension at each step in either case.
This lower bound does not apply to a factorized nonlinear representation.

The code limits dimensions before constructing lifts and Kronecker products.
It uses dense BigFloat matrices; large dimensions can still be expensive.
No general compression or speed advantage is established. Matrix powers,
near critical resolvents and nonnormal matrices require numerical care.
The measurement script records process working set separately from allocation
volume and compares signed, divided and matrix representations.
## Repeated presence compression

`matrix_repeated_presence` constructs an exact compressed realization for
independent non-removing surveys on a static population. For a group of `m`
surveys sharing detection probability `p`, let the state be the number of
surveys still without a detection. Adding one individual changes state `h` to
`j` with probability `binomial(h,j) (1-p)^j p^(h-j)`. Start in state `m`
and accept state zero. After `i` individuals the acceptance probability is
`[1-(1-p)^i]^m`. Independent groups combine by Kronecker products.

The dimension is the product of `m+1` over distinct probabilities. The
constructor checks the dimension limit before allocating matrices. Grouping
requires identical probabilities and independent surveys. This construction
does not establish a compression rule for arbitrary dynamic or removing
surveys. See `validation/repeated_presence_benchmark.jl` for comparisons.

## Comparative presence measurements

The [backend comparison](../../validation/presence-backend-comparison-20261216.log)
measures warm construction time and allocations for derivative, divided and
matrix representations at two, four and six static presence surveys. It
includes distinct, identical and rare detection probabilities. Peak working
sets include package loading. The independent reference uses 1,024-bit direct
probabilities.

At six rare surveys the default derivative result had relative error
7.5e-8, while the divided and matrix results were below 2e-76 in these cases.
The [512-bit derivative run](../../validation/presence-derivative512-20261216.log)
reduced the error to 8.6e-17 at the public Float64 return boundary. The
divided representation allocated about 21 MB for six distinct reports,
compared with 0.57 MB for the default derivative and 1.22 MB for the dense
matrix construction. These are small static examples, with no general
performance or stability guarantee.
