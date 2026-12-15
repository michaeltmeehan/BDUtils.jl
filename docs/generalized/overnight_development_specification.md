# Aim 1 — Overnight analytical reconstruction and validation programme

Save this specification as `docs/generalized/overnight_development_specification.md`.

Create and maintain an accompanying persistent progress register at `docs/generalized/overnight_development_progress.md`.

## 1. Starting checkpoint

Work on branch `feature/generalised-sampling`.

The latest independently reviewed remote checkpoint is:

22991a35338b4814133d801edf4982d890741d90

Completed analytical recovery.

The verified baseline contains 17,952 passing regression tests, including 4,138 independent analytical-versus-finite-state C2e comparisons and 2,669 backward observation adjoint checks.

The non-cumulative analytical forward filter, derivative-basis backward filter and analytical smoother are operational within their documented supported domains.

Preserve this checkpoint and all existing user changes.

## 2. Overall objective

Complete as much as possible of the remaining Aim 1 mathematical and computational research programme, prioritising the original R01–R18 results before supplementary developments.

Work autonomously through the following packages in their specified priority order.

Use persistent Goal execution and repository-based progress tracking. Individual milestones are not reasons to terminate the overall Goal.

## 3. Authoritative references

Read and use:

- aim1_specification.tex
- aim1_supplement.tex
- aim1_supplement2.tex
- docs/generalized/implementation_plan.md
- docs/generalized/verification_register.md
- docs/generalized/analytical_likelihoods.md
- docs/generalized/analytical_recovery_specification.md
- docs/generalized/analytical_recovery_progress.md
- Existing genealogy convention documentation.
- Existing generalized source files.
- Dedicated analytical tests.
- C2e reference datasets.

The recovered analytical implementation supersedes historical statements describing non-cumulative forward/backward filtering as unimplemented.

Preserve the existing finite-state reference implementation, established genealogy density measure, legacy functionality and multitype functionality.

## 4. Package A — Analytical conditional population sampling (R16)

Implement analytical FFBS and BFFS sampling for supported non-cumulative observation schedules.

Use the existing positive forward likelihoods, derivative-basis backward likelihoods and analytical smoothing interfaces.

### A1. Conditional transition distributions

For forward message α and transition or observation kernel U, implement the backward conditional distribution

P(N_previous=i | N_next=j, observations)
∝ α(i) U(i,j).

For backward message L, implement the forward conditional distribution

P(N_next=j | N_previous=i, observations)
∝ U(i,j) L(j).

Use the analytical conditional PGF constructions in R16.

For interval FFBS, exploit coefficient extraction from

g′(z)ᵏ M(xg(z)).

For interval BFFS, use the single-state propagated PGF

F_i(z)=g′(z)ᵏg(z)ⁱ

paired with the subsequent derivative-basis backward message.

Avoid constructing a population-truncated transition matrix in the analytical sampler.

### A2. Population sampling

Implement population sampling through analytical probabilities, conditional PGFs or an equivalent mathematically justified construction.

Support:

- Finite and infinite population support.
- Conditional initial populations.
- Fixed terminal population constraints.
- Arbitrary requested sampling times.
- Pre/post observation states.
- Hidden and total populations.
- Consistent genealogy lineage-count shifts.
- Reproducible random-number generation.
- Explicit failure when numerical limits prevent reliable sampling.

Do not silently renormalise a truncated PMF and present it as an exact sampler.

If an extraction limit or tail tolerance is required, report it explicitly and distinguish numerical sampling approximation from analytical likelihood propagation.

### A3. Instantaneous conditional outcomes

Implement conditional sampling of latent event outcomes, including:

- Removing versus non-removing occurrences.
- Scheduled survey removal counts.
- Reconstructed versus hidden detections where applicable.
- Sampled-tip removal status.
- Unobserved survey outcomes.

Weight each compatible biological outcome by its subsequent backward likelihood.

Verify that recorded observations remain satisfied in sampled trajectories.

### A4. Validation

Use independent finite-state conditional transition kernels and elementary analytical examples.

Validate:

- Conditional transition probabilities.
- FFBS and BFFS marginal agreement.
- Joint distributions across two or more times.
- Latent outcome distributions.
- Initial and terminal constraints.
- Impossible records.
- Genealogy lineage-count consistency.

Use seeded Monte Carlo validation with statistically justified tolerances and deterministic transition-law checks.

Do not rely solely on agreement of sample means.

Package A is complete when both analytical sampling directions are operational and independently validated.

## 5. Package B — Continuous-time conditional simulation (R17)

Implement continuous-time conditional trajectory simulation through the Doob-transform construction.

### B1. Conditional event rates

For compatible state-changing events with original intensity a_ij(t), use

a*_ij(t)=a_ij(t)L_j(t)/L_i(t).

For fixed-k genealogy-compatible intervals, the basic binary birth and death intensities are

λ(2k+i)L_(i+1)(t)/L_i(t)

and

μiL_(i−1)(t)/L_i(t),

subject to the documented mechanism and surveillance conventions.

Use the recovered stable backward-ratio functionality.

Distinguish hidden births from reconstructed side-branch births when recording biological event types.

### B2. Conditional waiting times

Implement conditional waiting-time survival

S_i(t,v)=exp(∫_t^v a_ii(s) ds)L_i(v)/L_i(t),

where a_ii is the diagonal of the appropriate compatible weighted generator.

Derive the no-state-change survival law using the actual event convention; do not incorrectly include marginalised biological self-events as state-changing jumps.

Use stable log-space calculations and root inversion.

Ensure backward message scales are accounted for consistently across different times.

Support:

- Constant rates.
- Piecewise-constant rates.
- Callable time-varying rates.
- Observation and rate-change boundaries.
- Endpoint constraints.
- Zero conditional intensities.
- Singular endpoint hazards.
- Rare conditional trajectories.

### B3. Biological events and observations

Simulate compatible latent events between recorded observations.

Apply exact recorded event operators at their specified times and sample latent outcomes conditionally.

Distinguish:

- Biological state-changing events.
- Biological self-events.
- Observed event densities.
- Scheduled observations.
- Genealogical branching, sampled tips and ancestors.

Do not fabricate events or alter recorded genealogical structure.

### B4. Independent validation

Include:

- Pure-birth endpoint bridges.
- Pure-death endpoint bridges.
- Static-population conditional sampling processes.
- Birth–death bridges.
- Genealogy-compatible side branching.
- Mixed continuous and scheduled records.
- Time-varying rates.

For a Yule process starting with one individual and conditioned on population m at T, use the independently derived bridge law

N(t)−1 ~ Binomial(m−1,F(t)),

where

F(t)=(exp(λt)−1)/(exp(λT)−1).

Validate birth-time distributions against the corresponding order-statistic construction.

Compare sampled conditional trajectories against analytical smoothing and independently converged finite-state results at multiple intermediate times.

Check endpoint satisfaction, event consistency, waiting-time laws and latent outcome probabilities.

Package B is complete when continuous-time conditional simulation is operational within the supported non-cumulative observation domain and independently validated.

## 6. Package C — Analytical cumulative-count inference

Complete the outstanding C3c, cumulative C3d, C4 and C5 extensions.

The existing PositiveMarkerMessage arithmetic and marked resolvent primitives were repaired during analytical recovery. Reuse and extend them.

### C1. Marked forward interval propagation

For active marker vector w, use

M_new(z,w)=G_z(z,w)ᵏ M(G(z,w),w).

Represent bounded marker coefficients as rational population PGFs.

Reuse the C1 marked LF series solver.

For

η(w)=η₀+δη(w),

implement the exact truncated identity

1/(1−η(w)z)=Σⱼ zʲδη(w)ʲ/(1−η₀z)ʲ⁺¹.

For k>0, use

(1−η(w)z)^(−2k)
=Σⱼ binomial(2k+j−1,j)zʲδη(w)ʲ/(1−η₀z)^(2k+j).

For an existing population resolvent R_b(z), composition with G=G₀+ΔG gives

R_b(G)=Σⱼ bʲΔGʲ R_b(G₀)ʲ⁺¹.

These series terminate exactly in the bounded marker algebra.

Implement the necessary population-PGF-valued series operations, marker convolution, composition, powers and coefficient extraction.

Preserve positive coefficients where mathematically justified. Do not clip signed intermediate quantities merely to force positivity.

Investigate alternative structured representations if expression growth becomes prohibitive.

### C2. Cumulative observation schedules

Support:

- Single cumulative-count windows.
- Multiple labelled mechanisms.
- Overlapping and nested windows.
- Removing and non-removing events.
- Recorded demographic births and deaths.
- Outcome-index and offspring-class filters.
- Intervening scheduled surveys.
- Presence and absence.
- Intervening genealogical events.
- Constant, piecewise and callable rates.

Preserve the existing `[start, stop)` convention.

Activate markers at their window starts and extract observed coefficients when windows close.

Exact observed events contributing to cumulative totals must increment every applicable marker exactly once.

Split latent event outcomes before applying outcome-specific marker increments.

Preserve the existing documented handling of ambiguous coincident boundaries.

Count truncation must be exact; population truncation must not be introduced.

### C3. Analytical marked backward likelihoods

Extend the derivative-basis representation to accommodate finite remaining-count coordinates.

Derive and implement backward interval and point-event operations using truncated marker jets of the existing LF and observation identities.

Keep the accumulated-count versus remaining-count convention explicit.

Correctly handle:

- Marker activation and extraction adjoints.
- Exact count constraints.
- Multiple active counters.
- Outcome-specific marker increments.
- Genealogy-compatible derivative factors.
- Signed terms and common likelihood scales.

Reuse the independent augmented finite-state backward implementation for validation.

### C4. Cumulative analytical smoothing

Implement the pairing of forward accumulated-count messages and compatible backward remaining-count likelihoods.

Sum over compatible active counter allocations.

Return:

- Absolute likelihoods.
- Forward and backward messages.
- Conditional population PGFs.
- Joint population/count probabilities.
- Marginal population summaries.
- Conditional count-allocation distributions.
- Pre/post and intermediate-time messages.

Verify forward–backward likelihood invariance across marker activation and extraction boundaries.

Do not condition a forward-filtered message on future window totals before their observation time.

### C5. Independent cumulative validation

Include:

- Static-population Poisson counts.
- Removing occurrence counts.
- Recorded birth/death counts.
- Multiple labelled markers.
- Overlapping Poisson windows.
- Intervening surveys.
- Genealogy-compatible cumulative observations.
- Exact events contributing to overlapping windows.

Reproduce the two remaining C2e fixtures:

- overlapping_cumulative_counts
- time_varying_rates

Use independently converged augmented finite-state references.

Compare individual population/count coefficients and joint distributions, not only total likelihoods.

Package C is complete when cumulative analytical filtering, backward recursion and smoothing are operational and independently validated within the specified domain.

If a particular cumulative extension is mathematically or computationally blocked, preserve all completed functionality, document the precise blocker and proceed with independent subsequent work.

## 7. Package D — Conditional trajectories with cumulative observations

Extend Packages A and B to cumulative-count observation schedules.

Use the conditional augmented-state process involving population and remaining count budgets.

For a biological event with population increment Δ and count increment J, use the appropriate conditional intensity

a*_e(t)=a_e(t)L_(i+Δ,c−J)(t)/L_(i,c)(t).

Handle count-only state changes, multiple simultaneous counter increments and outcome-specific event classes.

Ensure all sampled trajectories reproduce observed cumulative totals exactly.

Implement:

- Analytical FFBS and BFFS with active counters.
- Conditional sampling of count allocations.
- Continuous-time conditional event simulation.
- Exact observed events consuming count budgets.
- Multiple overlapping windows.

Validate against independently enumerated augmented-state distributions and elementary conditional Poisson event-time laws.

## 8. Package E — Integrated validation and computational assessment (R18)

Develop a comprehensive end-to-end validation matrix.

Include all seven C2e datasets, elementary analytical special cases and challenging parameter regimes.

Compare:

- Absolute likelihoods and log likelihoods.
- Forward and backward messages.
- Filtered and smoothed population distributions.
- Population moments and quantiles.
- Joint conditional transition distributions.
- Conditional trajectories.
- Latent outcome distributions.
- Cumulative count allocations.
- Numerical stability.
- Runtime and memory.

Record representation diagnostics:

- Forward expression nodes and depth.
- Resolvent multiplicities.
- Backward derivative order.
- Number of backward basis terms.
- Active marker dimensions.
- Signed cancellation diagnostics.
- Coefficient extraction costs.

Distinguish allocation volume from peak resident memory and compilation time from steady-state evaluation time.

Benchmark across population sizes, observation counts, recording frequencies and heterogeneous observation sequences.

Use resource limits and explicit computational diagnostics to prevent uncontrolled memory consumption.

Do not claim uniform analytical speed advantages without supporting measurements.

## 9. Package F — Temporal aggregation experiments (R26–R28)

Implement the comparison between:

1. Exact continuous occurrence-time observations.
2. Exact cumulative-count observations.
3. Scheduled-survey approximations to cumulative recording.

Use the mathematical results in R26–R28.

Validate elementary expected-count and expected-population formulas, small-window expansions and the stated endpoint total-variation bounds.

Respect the assumptions under which those bounds were derived.

Do not extend endpoint probability bounds directly to genealogy-density errors without a separate derivation.

Investigate:

- Recording-window duration.
- Birth and death rates.
- Sampling intensity.
- Removal probability.
- Initial population size.
- Observation heterogeneity.

Separate information loss due to temporal aggregation from model misspecification introduced by scheduled approximations.

Produce reproducible numerical tables, figures and scripts.

## 10. Package G — Remaining observation-domain extensions

Investigate and implement, where mathematically and numerically justified:

- Lower-threshold scheduled observations.
- Known-removal presence observations.
- Known-removal absence and unconditional surveys.
- Additional compatible recorded demographic events.

Reuse the independent finite-state observation kernels.

Provide precise mathematical derivations and independent operator-level tests.

Do not silently broaden the supported model domain or treat constrained observations as unconstrained.

## 11. Package H — Positive divided-difference backward backend (R22–R25)

Begin this package only after the core analytical reconstruction and simulation work is complete or a precise blocker has been documented.

Implement the positive divided-difference basis using complete homogeneous polynomial representations.

Support:

- Repeated and coincident nodes.
- Regular zero-node behaviour.
- Subtraction-free presence updates.
- LF interval propagation.
- Exact occurrences.
- Scheduled counts.
- Genealogical observation operators.
- Positive smoothing pairings.

Use the exact identities in R22–R25.

Do not evaluate divided differences through numerically unstable subtraction tables when nodes nearly coincide.

Compare against the conventional derivative-basis backend, independent finite-state calculations and high-precision references.

Investigate whether positivity improves rare-observation and heterogeneous-presence stability, and quantify its computational cost.

## 12. Package I — Positive matrix backward representations (R29–R37)

Begin only after the higher-priority packages.

Implement a separate experimental backend based on

L_i=aᵀTⁱb,

with nonnegative representation components.

Use the second supplementary specification.

Develop and validate:

- Exponential and derivative-basis embeddings.
- Divided-difference embeddings.
- LF matrix-function propagation.
- Exact occurrence block lifts.
- Scheduled count block-Toeplitz lifts.
- Presence and absence updates.
- Genealogical point operators.
- Threshold-count saturation.
- Finite-state reporting automata under their stated assumptions.
- Matrix smoothing pairings.
- Conditional phase-type sampling where the required positive forward realisation exists.

Investigate representation-dimension growth and the R37 lower-bound examples.

Do not claim bounded representation complexity or universal computational superiority.

General overlapping matrix-valued marker propagation and hybrid compression should remain explicitly provisional unless separately derived and validated.

## 13. Execution discipline

Use persistent Goal execution.

After each iteration:

1. Update the persistent progress register.
2. Record actual implementation changes.
3. Record executable validation evidence.
4. Identify remaining requirements.
5. Continue with the next highest-priority incomplete task.

Use logically coherent milestone-level Git commits to preserve verified progress.

Do not automatically push changes to the remote repository unless separately authorised.

Preserve user modifications and do not rewrite existing history.

Do not stop after creating infrastructure, fixing an ordinary bug, passing a focused test or completing one intermediate package.

Resolve discrepancies by deriving independent mathematical oracles and adding regression tests.

If a genuine blocker cannot be resolved, document the exact issue and continue independent work.

Do not repeatedly rerun long tests without intervening changes.

Use focused tests during implementation and full regression suites at major validated milestones.

Store new validation logs and status records in a dedicated validation subdirectory rather than adding further logs to the repository root.

Do not delete existing validation evidence.

## 14. Acceptance and completion reporting

Maintain separate acceptance checklists for Packages A–I.

For each package, record:

- Implemented functionality.
- Mathematical results addressed.
- Supported and unsupported domains.
- Independent validation cases.
- Explicit numerical tolerances.
- Confirmed test counts.
- Runtime and memory evidence.
- Git checkpoint.
- Outstanding mathematical verification.

At the end of execution, run the complete regression suite, package precompilation, loading and git diff --check.

Update:

- Implementation plan.
- Verification register.
- Analytical likelihood documentation.
- Conditional simulation documentation.
- Cumulative observation documentation.
- Research-result validation status.
- Overnight development progress register.

Distinguish computational validation from personal mathematical verification and literature novelty assessment.

The primary target is completion of the original analytical reconstruction and conditional simulation programme, including cumulative observations.

Supplementary positive representations are additional objectives, not substitutes for unfinished core functionality.

Continue autonomously through all feasible packages in priority order until the Goal is complete, the execution budget is exhausted, or a genuine external blocker prevents further independent work.

Never mark incomplete requirements as satisfied.

Produce a final consolidated report and preserve a reproducible, preferably fully regression-tested workspace.
