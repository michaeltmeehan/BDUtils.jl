# C3b analytical forward likelihoods

## Earlier C3b implementation status

The paragraphs in this section document the earlier C3b baseline. The recovery
status below supersedes statements about missing unified filtering.

`PositiveForwardLikelihood` now wraps the positive factor graph and keeps a
normalization flag separate from its accumulated log scale. `positive_forward`
constructs a nonnegative likelihood expression; interval updates compose with
an LF transition and optionally multiply by `g'(z)^k`. The interval operation
is exact algebraically for admissible nonnegative LF parameters, subject to
floating-point arithmetic. It deliberately does not infer observation-killed
versus marginalized transitions: callers must supply the appropriate LF
transition. Constant, piecewise, and callable rates can use existing
`transition_piecewise`/`transition_ode` machinery to construct that transition.

The model interval overload implements population propagation through the
existing LF transition API and fixed-lineage genealogy-compatible propagation
through `Q(z)=λz²-γz+μ`. For genealogy-compatible intervals, every mechanism
contributes to `γ`; only mechanisms outside the explicitly selected genealogy
set contribute compatible hidden births/deaths. `genealogy=false,k=0` means
genealogy is missing and sampling is marginalized; `genealogy=true,k=0` means
an observed empty genealogy. Tests cover constant, piecewise-constant and
callable rates, zero duration, pure birth/death, critical and near-critical
rates, several `k` values, missing/empty genealogy, and finite-state checks.

The forward observation adapter implements the standard complementary
occurrence update for mechanisms whose marked event outcomes encode removal as
offspring 0 and retention as offspring 1. Its hidden term is
`ω[r+(1-r)z]M′(z)`; its reconstructed term is `kω(1-r)M(z)`. The independent
finite-state kernel comparison and elementary polynomial oracle pass for this
domain. Offspring-2 outcomes are demographic branching events and are rejected
by this complementary occurrence adapter. Exact scheduled count/range updates
use positive derivatives and polynomial factors for imperfect detection and
known/unknown removal; unconditional unrecorded surveys use affine composition.
Presence uses a subtraction-free positive affine-difference identity on the
positive expression grammar, and absence uses affine composition. Branching,
tip, ancestor and terminal genealogical point operators are available with the
documented fixed-lineage conventions. Lower-threshold observations remain
unsupported in this positive adapter; no signed fallback is claimed.
Validation against finite-state kernels covers these operators and the listed
input PGFs. Cumulative interval propagation now supports finite marker-valued
LF composition of rational population PGFs, active
`CumulativeCountObservation` windows with outcome selectors, exact count
selection, and coefficientwise scheduled survey updates. The
`positive_cumulative_forward_filter` driver combines these operations over
overlapping windows and scheduled count/presence/absence/survey records. It
activates each marker at its window start and extracts the reported count at
closure, so intermediate messages contain only currently open counters and
population support remains untruncated. The returned `history_active_windows`
maps each compact history message to its original window indices; the final
`message` retains the full window-coordinate shape with all exact totals
selected. Piecewise-rate breakpoints split the marker LF ODE automatically;
callable rates use the adaptive ODE solver.
The driver can also propagate a reconstructed-lineage count through all
continuous intervals using the existing genealogy derivative factor. It
applies scheduled branching, tip, ancestor and terminal genealogy point
operators coefficientwise, updating the lineage count at branching and tip
events; matching active mechanism windows receive the corresponding point
event count. Marker support remains exact and the population PGF remains
untruncated.
For a recorded occurrence on a hidden individual, the cumulative driver now
supports offspring 0, 1 and 2. The population PGF update is proportional to
`z^offspring * M′(z)`, the removal filter treats only offspring 0 as removing,
and each active matching marker increments according to the realized outcome
index. Reconstructed offspring-1 occurrences retain their existing `kω`
factor; a reconstructed offspring-2 birth contributes `2kω z M(z)` under the
documented ordered side-branch convention. Exact hidden birth/death schedules
match the independent augmented finite-state likelihood and final PMF within
`2e-9`, and the reconstructed side-branch point operator matches its
independent finite-state operator. Cumulative backward recursion and
smoothing remain unimplemented.
No approximate simplification or pole merging is performed. Diagnostics are
available through `positive_size`; broader cost estimates and automatic growth
limits remain future work.

This is partial C3b coverage, not completion of the phase acceptance matrix.

## Representation decision

C3a implemented `RationalLikelihood`, a scalar univariate numerator/denominator
polynomial ratio with ascending polynomial coefficients, and an experimental
positive-factorised resolvent expression. The factorised expression is the
preferred primary form for nonnegative PGF likelihoods; polynomial ratios are
the secondary form for signed/general weighted messages. Neither is yet a
complete transition/observation message backend. The ratio supports signed
addition/subtraction, multiplication, composition by a polynomial inner map,
LF PGFs, scalar derivatives and coefficients, and multiplication by powers of
an LF derivative. Exact trailing-zero trimming and denominator-leading
coefficient normalization provide basic canonical simplification. The type is
independent of the finite-state backend and leaves room for a future expression
graph or matrix-realisation interface.

Polynomial ratios are the practical initial representation for C3 because the
requested likelihood algebra includes signed subtraction and polynomial
products, and derivative/coefficient operations are straightforward. Partial
fractions are poor as a primary representation near repeated or coalescing
poles: residues become ill-conditioned and require special limiting cases.
An expression graph could reduce duplicated subexpressions, but needs cost and
rewrite policies not justified by this first backend. Numerator and denominator
degree can grow under repeated composition, differentiation and products; this
implementation does not promise bounded expression size or good conditioning
at high degree.

The positive graph supports constants, monomials, resolvents, sums and
products without merging repeated poles. It evaluates, differentiates,
extracts coefficients, composes affine maps and LF maps, multiplies by LF
derivative powers, and evaluates a subtraction-free scalar presence update.
Independent negative-binomial checks at `d=1,5,10`, `η=0.1,0.5,0.9`, and
coefficient indices 0, 1, 5, 20 pass at `rtol=2e-14` for repeated positive
resolvent factors. Polynomial ratios pass the tested low-order checks at
`rtol=2e-8`, `atol=1e-15`. Rare presence at `p=1e-9` was compared against a
128-bit BigFloat direct formula; the subtraction-free positive expression is
closer than Float64 direct subtraction.

R24's positive resolvent grammar has useful subtraction-free presence
identities and can avoid catastrophic cancellation for rare detection. Its
resolvent composition identity is algebraically attractive when parameters and
denominators lie in the admissible nonnegative domain. The specification
explicitly leaves an efficient positive marker-jet implementation open, and
the representation does not directly support general signed messages. It is
therefore the recommended primary architecture on the nonnegative PGF domain,
subject to optimization and complete operation coverage. A local microbenchmark
for `d=20, η=0.9`, 10,000 evaluations at `z=.99` took about 10 ms for the
current factor tree and 0.6 ms for the expanded ratio; recursive graph traversal
allocates more. The factor tree retains `d` resolvent nodes; the ratio stores
`d+1` denominator coefficients. This local timing is not a broad performance
claim. Expanded polynomial ratios can lose precision through cancellation,
especially for high derivatives, close poles, near-unit poles and tiny signed
likelihoods. BigFloat does not remove poor conditioning. Future matrix-argument evaluation will require a separate
generic scalar-operation or expression-node interface; no matrix realisation
is implemented here.

## API and scope

See `RationalLikelihood` in `src/generalized/rational_likelihood.jl` for
constructors, value/derivative/coefficient evaluation, arithmetic, polynomial
composition, LF conversion, derivative-power multiplication and rescaling.
Constants and point masses are polynomial special cases. Derivatives use
truncated Taylor division. Poles raise `DomainError`; this code does not clip
invalid coefficients, select partial-fraction branches, or estimate a global
forward error bound. Scalar composition currently accepts a polynomial inner
function; arbitrary LF-in-LF composition and marked series are future work.

## Numerical validation

`validation/c3a_nb_sweep.jl` tests `η=0.1,0.5,0.9,0.99,0.999`, multiplicities
`1,5,10,20,50,100`, values at `.99,.999,1`, moments and coefficients through
100, with selected 256-bit BigFloat checks. Expanded-denominator componentwise
condition number at one is `((1+η)/(1-η))^d`, ranging from 1.22 to about
`1e229` on this grid (`η=.999,d=100` exceeds Float64 range).

Float64 ratios are accurate for low multiplicity and small poles, but evaluation
error reaches `1.2e-4` at `η=.9,d=10`, order `1e-3` to order one at `η=.99,d=10`,
and order one for multiplicities ≥20 near-unit poles. At `η=.5,d=50`, the
value at one loses essentially all accuracy. High-index coefficient extraction
is even more sensitive: at `η=.1,d=20,n=100`, relative error is about 0.64;
larger multiplicities exceed `1e12`. First and second moments show the same
near-pole failures. With 256-bit arithmetic, `η=.99,d=20` evaluation is about
`1e-32` relative error, while `d=100` still loses the result because the
condition number requires substantially more precision. Positive factorised
coefficient recurrences remain stable in tested repeated-pole regimes.

Therefore expanded ratios are **not sufficiently stable as a general primary
forward representation**. Use a positive factor graph for nonnegative PGF
likelihoods and keep the polynomial ratio for signed/general algebra, with
precision escalation or finite-state fallback as needed. Partial fractions
remain poorly conditioned at repeated/coalescing poles. The current positive
prototype has no general shared-graph heterogeneous-presence rewrite, automatic
long-sequence rescaling, matrix arguments, or marked coefficient jets. No
approximate pole merging is done.

Across C2e query-time posterior PMFs, maximum hidden-population TV distances
for 20→40 were `2.21e-10, 1.06e-13, 1.64e-15, 1.67e-9, 2.09e-9, 1.95e-16,
1.86e-10` in dataset order; for 40→80 they were at most `2.91e-10`. Maximum
mean differences were `3.92e-8`, variance differences `7.30e-7`, quantiles
were unchanged on tested discrete supports, and boundary mass was below
`6.6e-21` and `1.7e-45` respectively. These are empirical fixture checks, not
general truncation bounds. R19–R39 remain provisional mathematical results.

## Recovery implementation status

The non-cumulative analytical recovery adds `analytical_backward_filter` and
`analytical_smooth`. They use signed derivative-basis backward messages and the
positive forward expression graph. Both return messages on either side of
observation boundaries; the smoother exposes conditional PGF, individual
probability, moment and quantile functions, with a separate reconstructed
lineage shift. Evaluating a finite set of probabilities does not truncate
propagation. Forward and backward messages carry separate log scales.

Supported observation operators include complementary occurrences, finite
count ranges (including known removals), presence/absence, unconditional
surveys, and reconstructed branching, tips, ancestors and terminal sampling.
Cumulative windows and lower thresholds remain unsupported by these analytical
APIs and must be rejected. The finite-state implementation remains independent.
Five non-cumulative C2e datasets have been compared at pre/post query times
against cutoff-40 finite-state results; the current evidence and outstanding
checks are tracked in [the recovery progress checklist](analytical_recovery_progress.md).
The derivative basis supports signed terms, which can become ill-conditioned
under severe cancellation; no universal error bound is claimed. Expression
size and repeated coefficient extraction can grow substantially for long,
heterogeneous schedules. Analytical cumulative smoothing, path sampling and
matrix representations remain out of scope.
Known removal counts are supported for finite count observations. Attaching a
known removal count to presence, absence, or unconditional survey records is
explicitly rejected by the analytical APIs. The independent finite-state
operators can represent some such combinations; they are not silently treated
as unconstrained by the analytical implementation.

For backward addition, overlapping basis terms with log scales separated by
more than 1,000,000 natural-log units are rejected to avoid unbounded precision
allocation. Smaller separations increase BigFloat precision as needed, but
severe cancellation and very large expression graphs remain computationally
expensive. Querying a finite PMF prefix or using a quantile extraction limit
does not truncate the underlying analytical propagation.
`backward_fixed_endpoint(n; k=...)` interprets `n` as the total endpoint and
uses `n-k` for the hidden endpoint. An endpoint below `k` is impossible.

`backward_linear_event_count(rate, duration, count)` supplies one exact
cumulative backward special case. Each individual experiences independent
state-preserving events at constant rate `rate`, and the likelihood is for
exactly `count` events during `duration`. It represents
`exp(-rate*duration*n) * (rate*duration*n)^count / count!` as a positive sum
of derivative-basis terms by expanding `n^count` with Stirling numbers of the
second kind. The representation has no population cutoff and agrees
coefficient-by-coefficient with the independently augmented finite-state
generator for tested populations 0–12 and counts 0–4. It does not propagate
population-changing events or implement general cumulative backward
recursion/smoothing.
# Current analytical interfaces

The noncumulative smoother uses the derivative backward basis. Cumulative
inference supports functional and derivative adjoints; see
[cumulative smoothing](cumulative_smoothing.md). Threshold surveys are
supported by the core backend. Experimental positive alternatives are
documented in [divided differences](positive_divided_differences.md) and
[matrix realizations](positive_matrix_realizations.md).
The historical recovery notes below describe earlier checkpoints.

### Fully recorded demographic events

For population-only, unmarked binary demographic models, a
`LikelihoodObservation(t, :demographic; mechanism=:birth, value=2)` records
an event of that mechanism with two offspring. Use `value=0` for zero
offspring or omit the value to integrate over the mechanism's outcomes.
Every event of each named mechanism is assumed recorded on the entire
interval. At least one record is required to select a mechanism. The
analytical filters and finite-state smoother automatically suppress those
mechanisms between records. Other mechanisms remain unobserved.

For population `i`, an event with `o` offspring has density
`i * a(t) * p_o` and changes the population to `i-1+o`. Its forward PGF
operator is `a(t) * p_o * z^o * F'(z)`. The backward operator follows
by differentiating `z^o * F'(z)` at each basis node. Event times use the
ordinary ordered time-density measure.

This extension excludes genealogy, marked or nonbinary mechanisms and
continuous trajectory sampling. An entirely empty event record cannot select
a monitored mechanism through this interface.
