# Genealogy conventions (C2d)

This note fixes a reference sample space, derives its likelihood, records the
legacy expression, and separates mathematical conventions from what the
current implementations have validated. A “genealogy likelihood” is not
defined until the process boundary, tree measure, and conditioning event are
specified.

## Reference model and sample space

Consider a single-type linear birth-death-sampling process with continuous
rates `λ(t)`, `μ(t)`, and `ψ(t)`. Each birth replaces one lineage by two;
death removes its lineage; a continuous sample occurs at rate `ψ`, is observed,
and is removing with probability `r(t)` (otherwise it continues). All sampled
tips, their event times, and their labels are observed. The primary reference
object is an **oriented, labelled, ranked, stem-origin genealogy**: daughters
of each birth have ordered slots, tip labels distinguish sampled individuals,
and internal events are ordered by time. Its dominating measure is the
disjoint union over event counts of Lebesgue measure on the ordered continuous
event-time simplex, times counting measure on discrete event types and
terminal outcomes, and counting measure on the finite daughter-slot and tip
label assignments. Ties have measure zero in the continuous part. Point masses
at a terminal sampling boundary use counting measure, not Lebesgue measure.
This is an event-time density, not a probability mass for an exact continuous
tree.

The stem-origin experiment starts with one lineage at process origin `s` and
observes through a fixed horizon `T`. Define `p(t)` as the probability that a
single lineage present at `t` produces no future genealogical samples in
`(t,T]`, including any specified terminal sampling event. For continuous
sampling and no terminal event,

```text
p'(t) = (λ(t)+μ(t)+ψ(t))p(t) - λ(t)p(t)^2 - μ(t),   p(T)=1.
```

This derivative is with respect to increasing calendar time while the
boundary condition is at the future horizon. Equivalently, in elapsed time
backwards from `T`, it is the standard extinction/no-sample Riccati equation.
At an independent terminal sampling event of probability `ρ`, `p(T-)=1-ρ`.
Distinguish this probability from `E_constant`: that helper uses an elapsed
time variable, `E(0)=1-ρ₀`, and parameter `ρ₀`.

## Independent subtree recursion

Let `L_x(t)` be the density of the observed future subtree below one
continuing lineage at time `t`, with respect to the measure above. Along an
edge with no observed event, define the no-observed-event propagation factor
`D(s,t)` by the linearized backward equation. Perturbing the terminal PGF in
one lineage gives the derivative of the observation-free single-lineage PGF:

```text
D(s,t) = ∂z g(p(t); s,t).
```

Here `g(z;s,t)` is the PGF at `s` for the number of descendants at `t`, with
future genealogical observations suppressed, evaluated at terminal argument
`z`; the displayed identity is the chain-rule linearization around the
no-future-sample boundary value `p(t)`. The statement assumes the same
boundary event and time orientation on both sides. In the constant-rate
standard genealogy-only model, `γ=λ+μ+ψ` and the linearized scalar equation is

```text
∂t log D(s,t) = 2λ(t)p(t) - γ(t),    D(s,s)=1,
D(s,t) = exp( ∫[s,t] (2λ(v)p(v)-γ(v)) dv ).
```

The `2λp` term is the derivative of the two daughter PGFs at the no-sample
fixed point; `-γ` is the probability of no intervening event on the lineage.
This derivation gives the oriented labelled ranked **stem** density by
recursion:

* an unobserved edge contributes `D(s,t)`;
* a binary event at `t`, with ordered daughter subtrees `A,B`, contributes
  `λ(t) L_A(t)L_B(t)`;
* a removing continuous sampled tip contributes `ψ(t)r(t)` and terminates;
* a non-removing sampled ancestor contributes `ψ(t)(1-r(t))` and continues
  through its child subtree;
* a terminal sample outcome contributes the corresponding Bernoulli
  probability (and its no-sample complement for each unsampled lineage).

Every extant lineage at horizon with no observed future sample contributes
`p(T)=1` absent terminal sampling, or the appropriate terminal no-sample
probability before a terminal operator. For the whole stem experiment, start
with `L(s)` and propagate to `T`; no survival or ascertainment divisor is
implicit. A death, an unobserved birth with a silent daughter, and an
unobserved non-removing sample are already integrated into `D` and `p`; they
must not be multiplied a second time.

For an empty observed genealogy from one founder through `T`, the likelihood
is exactly `p(s)`. For a single removing sample at `u` followed by no other
samples, it is `D(s,u) ψ(u)r(u)` times the no-sample contribution of any
continuing lineage (none for a removing tip). A single non-removing sample
with no later observed sample contributes `D(s,u)ψ(u)(1-r(u))p(u+)` when the
post-sample lineage is required to have no later samples. A terminal mass
sample is a probability factor, not a rate density.

## Origin, reconstructed root, and 2λ conventions

The **process origin** is the start boundary of the forward population
experiment. The **reconstructed root** is the oldest branching event retained
after pruning lineages with no observed samples. They need not coincide. A
stem-origin likelihood integrates from process origin and includes the
probability of the observed stem/no-sample history before that root. A
crown-origin likelihood conditions on or starts at the reconstructed crown
split and has no pre-crown stem factor; a crown tree with two daughter clades
has a distinct founder assignment from a stem tree with one founder.

At a branching event, `λ` is the density for a **specified ordered daughter
assignment** under the oriented reference measure. If the two daughter
subtrees are distinct in labelled slots and the sample space sums over the two
assignments, the corresponding un-oriented/unordered event contribution is
`2λ`. If daughter slots are not summed and the ordering is retained, it stays
`λ`. For identical daughter subtrees, quotienting by daughter exchange changes
the symmetry factor; it is not uniformly `2λ`. These are measure conversions,
not alternate biological birth rates.

Likewise, labelled versus unlabelled trees differ by the label-permutation
count only when labels are actually forgotten; ranked versus unranked trees
differ by the number of compatible internal-event orderings only when that
ordering is not already represented by the time simplex. With distinct
continuous times ranking is implicit in the ordered simplex; tied or
simultaneous events require a separate point-event convention. No universal
`2^b`, `b!`, or root factor can be inserted without the precise quotient map.

Unconditional likelihood is the density under the original process law.
Conditioning on successful sampling divides by the probability of at least one
sample (for the declared sampling definition and horizon). Conditioning on
population survival divides by a survival probability instead. Conditioning
on a genealogical representation (for example, a crown tree with at least two
sampled descendants) is a different event and generally depends on rates and
sampling. These ratios are parameter-dependent, not combinatorial constants.

## Legacy `bd_loglikelihood_constant`

The code uses `E_constant(τ)` satisfying, in elapsed time,

```text
E' = -(λ+μ+ψ)E + λE² + μ,    E(0)=1-ρ₀,
g' = -(λ+μ+ψ) + 2λE,         g(0)=0.
```

Thus `g(τ)=log D` only under the matching no-sample boundary and time
orientation. For each TreeSim tree, the implementation sets `T=max(tree.time)`
and assembles

```text
log(1-E(T))
+ Σ_binary [log λ + g(T-t)]
+ Σ_leaf [log ψ + log(r+(1-r)E(T-t)) - g(T-t)]
+ Σ_sampled-unary [log ψ + log(1-r)].
```

`ρ₀` is **not used** by the tree likelihood's root term because
`E_constant(T,pars)` depends on `ρ₀` through its initial condition; it is used
there indirectly. (At `T=0`, that term is `log ρ₀`.) The root term is a
one-lineage survival-to-sampling factor at the maximum stored node time, not
the process-origin-to-root stem likelihood. TreeSim defines `Root` as a
structural node with one or more children; it does not say that the node is a
biological split or process origin. The current TreeSim bridge separately
requires its root time to equal an explicit process origin.

Term by term, relative to the reference recursion: a binary node contributes
`λ` but its edge propagation is represented by a `g` at age `T-t`; a sampled
unary node has the event intensity but no explicit post-sample propagation;
and a sampled leaf uses the mixture `r+(1-r)E` and the inverse propagation
`-g`, rather than a direct terminal `r` event and the forward `D` factors on
all incident edges. The complete sum can be rearranged under particular
crown/stem, orientation, and terminal conventions, but it is not the
unconditional stem density just derived. Its root term is a sampling/survival
conditioning convention, not a general successful-sampling divisor. There is
no empty-tree likelihood and `ψ>0` is required. The available TreePar
comparison (see `validation/LIKSHIFTSTT_SMALL_TREE_DERIVATIONS.md`) confirms
additional root and topology conventions; it does not establish equivalence
to the stem sample space.

Accordingly, the legacy discrepancy includes parameter-dependent propagation
and root/conditioning terms, not only a constant daughter-label factor. No
empirical correction is justified. Changing the public legacy likelihood
would redefine its probability law, so a correction must be introduced only
as a separately named convention/API with an explicit process origin,
horizon, tree measure and conditioning option. No such correction is made in
C2d.

## Finite-state implementation and evidence status

`finite_state_smooth` and `finite_state_cumulative_smooth` evaluate an
unnormalised joint event-time density and survey probability for a fixed
founder assignment and specified continuing-lineage representation. The
hidden state is `i`, reconstructed lineages are `k`, and total population is
`k+i`. Its current interval diagonal is `-γ(k+i)` and its compatible
reconstructed side-branch term is `2λk`; point branching/tip/ancestor/terminal
operators are event-rate densities or probabilities. These are precisely the
finite-state specification conventions. They do not by themselves define a
probability over TreeSim's unlabelled/unranked shapes, and they do not
normalize by successful sampling, population survival, sample count, or
genealogical representation.

Mathematically established above: reference sample space, subtree factors,
the origin/root and conditioning distinctions, and why `λ` versus `2λ` is a
measure choice. Implementations independently validated: current tests cover
finite-state operators, several count/survey combinations, the adapter's
basic mapping, and legacy helper ODEs. They do **not** validate every requested
small-tree regime or a general identity of absolute likelihoods. The legacy
expression is recorded exactly and its mismatch is structural and
parameter-dependent. Unsupported in the current API: normalized successful-
sampling/population-survival/crown-representation conditioning and an
unconditional empty genealogy in `bd_loglikelihood_constant`. Outstanding
personal verification: confirm the independent PGF linearization against a
hand-worked nonconstant-rate example and independently review the TreeSim
package's labeling/ranking quotient assumptions before claiming a general
adapter-to-reference likelihood match.

## TreeSim adapter contract

`treesim_genealogy_schedule` accepts a structurally valid single-root tree
with `Root`, `Binary`, `SampledLeaf`, and `SampledUnary` nodes. It requires an
explicit origin, horizon, branching rate and sampling rate. A `SampledLeaf` is
encoded as a tip with caller-specified removal probability; `SampledUnary` is
encoded as a sampled ancestor. TreeSim itself stores neither removal status
nor sampling mechanism. Terminal sampling is added only when its probability
is explicitly supplied. Empty observed genealogy is `GenealogySchedule([])`;
missing genealogy is `nothing`. The adapter reports event-ordered lineage
counts with `k0=1`; tied-time ordering follows stable node order and must be
reviewed by the caller.

The current adapter's root-at-origin convention is a declared bridge
convention, not a TreeSim guarantee. TreeSim's structural `Root` need not be
the reconstructed binary root. Forests, `UnsampledUnary`, malformed trees,
unsupported event mechanisms, and biologically incompatible removal
assignments are outside the adapter's supported domain.

## C2d computational validation record

`test/runtests.jl` now independently checks the requested elementary cases in
the measure fixed above. Sampling-only cases use constant `ψ=0.6`, horizon
`T=1.3`, and event times `u=0.4`, `v=0.9`; they start from one reconstructed
founder (`k0=1`) except the empty schedule, which starts from one hidden
founder (`i0=1,k0=0`). The corresponding likelihoods are

```text
empty:                         exp(-ψT)
removing tip at u:             ψ exp(-ψu)
non-removing sample at u:      ψ exp(-ψT)
ancestor at u, removing tip v: ψ² exp(-ψv)
terminal sample only:          ρ exp(-ψT)
ancestor plus terminal sample: ρ ψ exp(-ψT).
```

They are unconditional stem-origin densities: no successful-sampling,
population-survival, or crown-representation conditioning is applied. The
removing tip benchmark is repeated at two horizons after its event to check
that a terminated lineage contributes no future waiting-time factor. These
checks use absolute tolerance `2e-11`.

Two labelled terminal descendants sharing a specified oriented binary event
use pure birth `λ=0.45`, split time `b=0.5`, horizon `T=1.2`, and mass-sampling
probability `ρ=0.3`. The independent closed-form Yule PGF is
`F_a(z)=ze^(-λa)/(1-z(1-e^(-λa)))`, with derivative
`F'_a(z)=e^(-λa)/(1-z(1-e^(-λa)))²`; the reference density is
`F'_b(p(b)) λ [ρ F'_(T-b)(1-ρ)]²`, where
`p(b)=F_(T-b)(1-ρ)`. It is compared to the finite-state likelihood at hidden
population cutoff 40 with relative tolerance `2e-8` and absolute tolerance
`2e-12`. This is one fixed daughter-slot assignment, not a factor-two
unoriented density.

For the propagation identity, a separate RK4 implementation integrates the
backward no-sample Riccati equation and Simpson's rule integrates
`2λ(v)p(v)-γ(v)`. A second RK4 calculation differentiates the terminal PGF
numerically by a symmetric step `1e-5`. The finite-state kernel starts from
hidden count zero, sums terminal hidden states, and is checked against `D^k`
for `k=1,2,3` at cutoffs 20 and 40. Rate schedules include constant,
piecewise-constant, and callable time-varying `λ,μ,ψ`. PGF versus integrated
`D` uses relative tolerance `3e-5`, absolute `2e-7`; finite-state cutoff
propagation uses relative `1e-4`, absolute `2e-7`. These tolerances cover the
finite-difference and truncation errors and are stated rather than calibrated
to alter any likelihood.

TreeSim checks compare the converted event kinds, times, rate/removal metadata,
origin, horizon, and pre/post lineage counts to an explicitly constructed
`GenealogySchedule`. They include branching, tips, sampled ancestors, terminal
mass metadata, a nonzero-horizon interval after the last sample, mismatched
origin, insufficient horizon, invalid terminal probability, and unsupported
`UnsampledUnary` structure.

The complementary integration test uses one automatically converted and one
manual schedule and the same birth, genealogical-sampling, and marked-report
mechanisms. Both schedules are combined with an exact marked occurrence,
partial-removal count survey, presence and absence surveys, and two overlapping
cumulative count windows. The plain smoother and cumulative smoother agree on
total log likelihood and smoothed population PMFs (or joint population/count
PMFs) at three query times to absolute tolerance `2e-11`. The event/window
boundary exclusion is respected.

### Status separation

**Computational validation:** the named likelihood benchmarks, three-way PGF
propagation checks, adapter conversion checks, and mixed observation
integration checks pass. Full-suite and precompile status is recorded in the
verification register.

**Mathematical status:** computations validate the specified equations and
fixed-assignment implementation on the checked regimes. They do not resolve
whether a different TreeSim consumer should quotient daughter slots, labels,
or rankings, nor do they add successful-sampling, survival, or crown
conditioning. The fixed oriented, labelled, ranked stem measure remains the
reference measure for this phase.

**Personal verification:** independently inspect the derivation of the
time-inhomogeneous PGF backward equation and TreeSim's package-level label and
ranking guarantees before claiming a general mapping beyond the tested
schedule contract. No legacy likelihood comparison or correction is part of
this computational validation. Do not start C2e.
