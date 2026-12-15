# Analytical backend recovery — Authoritative implementation brief

Save this entire brief as `docs/generalized/analytical_recovery_specification.md`.

Use this document as the authoritative specification and acceptance criteria for the active Goal. Maintain a persistent checklist alongside it in `docs/generalized/analytical_recovery_progress.md`.

## 1. Objective

Complete a functioning, independently validated non-cumulative analytical forward–backward population reconstruction framework for BDUtils.jl.

Work on branch `feature/generalised-sampling`.

The independently reviewed remote commit was `fd749926037d6c9a958901dbd708caed068f98c2`. Subsequent local changes have partially corrected backward likelihood arithmetic.

The last successful full regression suite contained 10,780 passing tests.

## 2. Authoritative mathematical references

Read and use:

- `aim1_specification.tex`
- `aim1_supplement.tex`
- `aim1_supplement2.tex`
- `docs/generalized/implementation_plan.md`
- `docs/generalized/verification_register.md`
- `docs/generalized/analytical_likelihoods.md`
- Existing genealogy convention documentation.

Preserve the independent finite-state reference implementation, documented genealogy density measure, existing legacy functionality and multitype functionality.

## 3. Authoritative defect register

The following defects were identified through independent source inspection of commit `fd74992`.

### D01 — Backward likelihood addition

Addition discarded the individual log scales of its operands.

For messages exp(s₁)A and exp(s₂)B, the correct sum is

exp(s)[exp(s₁−s)A + exp(s₂−s)B],

where s = max(s₁,s₂).

The latest local implementation reportedly fixes this. Verify the correction and include its regression tests in the full suite.

### D02 — Backward log-likelihood evaluation

The original implementation used `log(abs(backward_value(...)))`, concealing invalid negative likelihoods and compromising numerical stability.

The latest local implementation reportedly introduces higher-precision accumulation and rejects negative likelihoods.

Verify:

- Positive likelihoods.
- Exactly zero likelihoods.
- Negative likelihood rejection.
- Signed cancellation.
- Extreme log scales.
- Stable adjacent-state likelihood ratios.

### D03 — Derivative-basis numerical stability

The original implementation converted large factorials to Float64 before completing basis evaluation.

Implement stable evaluation, including high derivative orders and near-zero nodes.

Investigate factorial-scaled coefficients or equivalent stable recurrences.

Support higher-precision validation where necessary.

### D04 — Marker coefficient scaling

Marker addition and convolution combine expressions with unequal log scales without correctly reconciling those scales.

Correct all public and internal marker arithmetic.

Adopt a consistent scaling convention for marker messages and consolidate duplicated implementations.

### D05 — Marked resolvent expansion

The original `positive_marker_resolvent` implementation omits zʲ from the exact truncated identity

1/(1−η(w)z) = Σⱼ zʲ δη(w)ʲ/(1−η₀z)ʲ⁺¹.

Correct the expansion.

The minimum independent test is η(w)=bw, giving

1/(1−bwz) = 1+bwz+b²w²z²+⋯.

Test individual population and marker coefficients, nonzero constant poles, multiple markers and nontrivial scales.

### D06 — Forward likelihood accumulation

The integrated forward filter repeatedly accumulates likelihood masses while retaining unnormalised messages, and then appears to add the final message mass again.

Establish a single mathematically consistent convention:

- Unnormalised messages, recovering the absolute likelihood from the final mass and scale; or
- Normalised messages with separately accumulated normalisation contributions.

Test multiple observations with independently derived joint likelihoods.

### D07 — Impossible observations

The forward filter uses a positive floating-point floor when evaluating the final mass.

Do not replace a genuinely zero likelihood with an artificial positive value.

Represent impossible records explicitly with zero likelihood and negative infinite log likelihood.

### D08 — Process origin and initial lineage counts

The forward filter hard-codes the process origin to zero and the initial reconstructed lineage count to one whenever a genealogy is supplied.

Make both quantities configurable.

Preserve the distinction between missing and observed empty genealogies.

Validate reconstructed lineage-count trajectories.

### D09 — Missing pre/post histories and query messages

The forward filter currently stores `nothing` for pre-observation messages and does not return actual messages for all requested intermediate evaluation times.

Implement correctly indexed pre/post observation messages and intermediate-time messages.

Preserve hidden versus total-population indexing.

### D10 — Unsupported observation handling

Explicitly reject observation combinations not supported by the analytical backend.

In particular, cumulative-count windows must not be silently ignored.

Observation ordering must follow the documented schedule semantics.

### D11 — Inadequate integrated validation

The existing integrated forward test largely compares total probability masses rather than individual population probabilities.

Replace or extend this with full distribution comparisons, absolute likelihood comparisons and independent analytical benchmarks.

The new backward arithmetic regression file must be included in the full suite.

## 4. Complete the analytical forward filter

Consolidate `positive_forward_filter` using the existing positive factorised rational PGF representation.

Support:

- Constant, piecewise-constant and callable rates.
- Population-based and genealogy-compatible interval propagation.
- Exact complementary occurrences.
- Scheduled counts with known and unknown removal outcomes.
- Presence and absence.
- Finite count ranges.
- Unconditional population-modifying surveys.
- Reconstructed branching.
- Sampled tips and ancestors.
- Terminal genealogical sampling.
- Manual and TreeSim-derived genealogy schedules.

The interval propagation identities are

M_new(z) = M(g(z))

and, for genealogy-compatible propagation,

M_new(z) = g′(z)ᵏ M(g(z)).

Return:

- Absolute likelihood and log likelihood.
- Forward messages and log scales.
- Pre/post observation messages.
- Messages at requested intermediate times.
- Hidden and total-population PGFs.
- Population probabilities, moments and quantiles.
- Representation diagnostics.

Lower-threshold observations may remain explicitly unsupported if no reliable implementation is available.

Do not introduce population-state truncation into analytical propagation.

## 5. Complete the analytical backward backend

Extend `src/generalized/backward_likelihood.jl`.

### Representation

Use finite sums

Lᵢ = Σₗ Σⱼ bₗⱼ φⱼ(i;uₗ),

where

φⱼ(i;u) = ∂ᵘʲ uⁱ.

The regular basis satisfies:

- φⱼ(i;u)=0 for i<j.
- φⱼ(i;u)=(i)ⱼuⁱ⁻ʲ otherwise.
- At u=0, φⱼ(i;0)=j! if i=j and zero otherwise.

Support signed coefficients, scale-aware arithmetic, exact combination of identical terms, stable evaluation and representation diagnostics.

### Interval propagation

Use the exponential-basis identity

U(uⁱ) = g′(u)ᵏg(u)ⁱ.

Obtain higher derivative updates through truncated Taylor jets and product/composition rules.

Alternatively, use the backward-time equations

du/da = Q(u),

dbⱼ/da = (k+j)Q′(u)bⱼ + [k(j+1)+binomial(j+1,2)]Q″(u)bⱼ₊₁.

For binary branching, Q″(u)=2λ.

Reuse existing LF transition laws and rate infrastructure.

### Observation operators

Implement backward counterparts of all supported non-cumulative forward operators.

For complementary occurrences:

U(uⁱ) = ωk(1−r)uⁱ + ω[r+(1−r)u]∂ᵤuⁱ.

For scheduled counts, extract the observed coefficient from

h_R(v)ᵏ h_U(u,v)ⁱ,

where

h_R(v)=1−p+p(1−r)v,

h_U(u,v)=(1−p)u+pv[r+(1−r)u].

For presence:

(1−pr)ᵏ[pr+(1−pr)u]ⁱ − (1−p)ᵏ[(1−p)u]ⁱ.

Absence is the second term without its negative sign.

Extend exponential updates to higher derivative components through finite differentiation.

Implement known removal outcomes, count ranges, unconditional surveys and genealogical observation operators.

Support terminal conditions including:

- No population constraint.
- Imperfect terminal sampling.
- Perfect terminal sampling.
- Fixed population endpoints.

### Integrated backward recursion

Implement backward filtering using schedule semantics compatible with the analytical forward filter.

Return messages at observation boundaries and arbitrary requested intermediate times.

Expose stable evaluation of:

- Lᵢ(t).
- log Lᵢ(t).
- Lᵢ₊₁(t)/Lᵢ(t).
- Lᵢ₋₁(t)/Lᵢ(t).
- Basis nodes, orders and coefficients.
- Accumulated log scales.

## 6. Implement analytical smoothing

For forward PGF

M(z)=Σᵢ Mᵢzⁱ

and backward likelihood

Lᵢ=Σₗ Σⱼ bₗⱼφⱼ(i;uₗ),

the unnormalised conditional total-population PGF is

Z(z)=Σₗ Σⱼ bₗⱼzᵏ⁺ʲ M⁽ʲ⁾(uₗz).

The conditional PGF is Z(z)/Z(1).

Account explicitly for both message scales.

Implement:

- Absolute observation likelihood.
- Conditional hidden and total-population PGFs.
- Individual population probabilities.
- Means, variances and quantiles.
- Pre/post observation smoothing.
- Intermediate-time smoothing.
- Explicit impossible-record handling.

Verify forward–backward likelihood invariance throughout observation schedules.

Distinguish finite PMF output extraction from population truncation of the underlying analytical inference.

## 7. Mandatory independent validation

Create dedicated analytical test files and include them in the full regression suite.

### Elementary benchmarks

- Every defect D01–D11.
- Unequal message scales.
- Signed cancellation.
- Zero-node derivative evaluation.
- High derivative orders.
- Impossible observations.
- Static-population Poisson occurrence likelihoods.
- Independent scheduled survey enumeration.
- Pure-birth and pure-death transitions.
- Fixed population endpoint constraints.
- Genealogy-compatible interval propagation.
- Mixed continuous and scheduled observations.
- Sampled ancestors and tips.
- Perfect terminal sampling.
- Long observation sequences requiring rescaling.

### Integrated benchmarks

Use the five applicable non-cumulative C2e datasets defined in `test/generalized/c2e_reference_datasets.jl` and its accompanying documentation:

1. Population occurrences.
2. Scheduled counts and presence observations.
3. Combined partial-removal observations.
4. Reconstructed genealogy.
5. Genealogy with complementary observations.

Use the actual repository fixture identifiers rather than assuming these descriptive names are exact identifiers.

For each dataset, compare:

- Absolute observation likelihood.
- Forward population messages.
- Backward likelihood messages.
- Smoothed population distributions.
- Individual population coefficients.
- Means and variances.
- Quantiles.
- Intermediate-time messages.
- Pre/post observation messages.
- Forward–backward likelihood invariance.

Use the independent finite-state implementation as the reference, with adequate cutoff convergence.

Do not compare forward-filtered distributions against smoothed distributions.

Do not limit validation to total probability masses.

Document numerical tolerances and observed discrepancies.

## 8. Computational assessment

Record representative:

- Runtime.
- Memory usage.
- Forward expression size and depth.
- Resolvent multiplicities.
- Backward derivative orders.
- Number of backward basis components.
- Signed cancellation diagnostics.
- Scaling behaviour.
- Population coefficient extraction cost.

Implement straightforward exact simplifications and caching where useful.

Do not undertake extensive unrelated optimisation.

## 9. Persistent execution and progress tracking

Use the active Goal to continue across execution turns.

After every iteration:

1. Record completed requirements in `docs/generalized/analytical_recovery_progress.md`.
2. Record source changes and executable validation evidence.
3. Identify incomplete requirements.
4. Continue with the next incomplete requirement.

An intermediate implementation milestone is not completion of the Goal.

Preserve existing uncommitted changes. Their presence is not a reason to stop implementation.

Resolve ordinary implementation errors autonomously.

If a particular observation class presents a genuine mathematical blocker, isolate and document it, then continue independent work.

Use persistent regression logs with separate completion and exit-status records.

## 10. Acceptance checklist

The Goal is complete only when all the following are satisfied:

- [ ] D01–D11 repaired and independently regression-tested.
- [ ] Existing focused backward arithmetic tests included in the full suite.
- [ ] Integrated non-cumulative analytical forward filtering operational.
- [ ] Analytical backward interval propagation operational.
- [ ] Analytical backward observation operators operational.
- [ ] Integrated analytical backward filtering operational.
- [ ] Analytical smoothing operational.
- [ ] Five applicable C2e datasets independently reproduced.
- [ ] Forward–backward likelihood invariance verified.
- [ ] Long-sequence numerical scaling validated.
- [ ] Computational diagnostics documented.
- [ ] Full regression suite passes.
- [ ] Package precompilation succeeds.
- [ ] Package loading succeeds.
- [ ] Git diff --check passes.
- [ ] Implementation plan updated.
- [ ] Verification register updated.
- [ ] Analytical likelihood documentation updated.
- [ ] Remaining limitations explicitly documented.

Do not mark the Goal complete based solely on focused tests, partial infrastructure or an incomplete implementation report.

## 11. Scope exclusions

The following are deferred until after this recovery task:

- Full cumulative-count analytical interval propagation.
- Cumulative forward–backward smoothing.
- FFBS and BFFS trajectory sampling.
- Continuous-time Doob-transform simulation.
- Positive divided-difference backward representations.
- Supplementary positive matrix representations.

Existing functionality in these areas must be preserved.

## 12. Immediate action

Save this specification and initialise the persistent progress checklist.

Then resume implementation immediately, beginning with verification of the latest local arithmetic corrections and continuing through the remaining defect register and analytical backend requirements.

Continue working under the active Goal until the acceptance criteria are satisfied, the execution budget is exhausted, or a genuine external blocker requires user intervention.