# Analytical backend recovery progress

Authoritative requirements: [analytical_recovery_specification.md](analytical_recovery_specification.md). Branch: `feature/generalised-sampling`.

## Iteration 1 — 2026-12-15

- Preserved existing uncommitted backward arithmetic changes. Included `test/generalized/backward_arithmetic.jl` in `test/runtests.jl`.
- Changed backward basis and message value evaluation to form falling factorials and powers in BigFloat before converting to Float64; message scaling is also applied before conversion. Added tests for zero nodes, order 200 with a near-zero node, extreme log scale and exact cancellation.
- Executed `julia --project=. test/generalized/backward_arithmetic.jl`: 8/8 passed. This is focused evidence; D01–D03 still need the full range of tests in the specification, including adjacent-state ratios.
- A full suite run was started before the latest source changes; it cannot establish acceptance of the latest state. A fresh persistent full-suite run remains required.

## Acceptance criteria

- [x] D01–D11 repaired and independently regression-tested.
- [x] Integrated non-cumulative analytical forward filtering operational.
- [x] Analytical backward interval and observation operators and integrated filtering operational.
- [x] Analytical smoothing operational and forward–backward likelihood invariance verified.
- [x] Five non-cumulative C2e datasets independently reproduced, including distributions and all required query messages.
- [x] Long-sequence scaling and computational diagnostics validated.
- [x] Full regression suite, precompilation, package loading, and `git diff --check` pass on final changes.
- [x] Implementation plan, verification register, analytical likelihood documentation and remaining limitations updated.

The following iteration entries are historical snapshots. The final audit and completed checks appear at the end of this document.

## Iteration 2 — 2026-12-15

- Reconciled unequal coefficient and outer scales in marker addition and convolution, consolidated the private convolution through the public implementation, and applied the outer scale to marker value extraction. Corrected the marked resolvent expansion to include the population monomial and the constant pole's scales.
- Added `test/generalized/marker_recovery.jl` and included it in the full suite. `julia --project=. test/generalized/marker_recovery.jl` passed 9/9; output and exit status are saved in `marker-recovery.log` and `marker-recovery.exit`. Tests cover unequal scales, the zero-pole geometric identity, and a scaled multivariate nonzero-pole identity. Further coefficient-level coverage and integrated marker validation remain required for D04–D05.
- The earlier full regression run exited successfully, but began before these changes and is not validation of the present tree. Final full-suite evidence remains outstanding.

## Iteration 3 — 2026-12-15

- Adopted the unnormalised-message convention for the current forward filter: its final log likelihood now comes from the final message mass and scale once, and an exactly zero mass returns `-Inf`. Observation history now stores the actual pre-observation message.
- Added configurable `origin` and `initial_lineages`, rejection of negative lineage trajectories, and post-event messages at requested query times. These are partial D06–D09 repairs; all specified schedule semantics, output forms and edge cases still need implementation and validation.
- Added `test/generalized/forward_recovery.jl` to the suite. The focused command `julia --project=. test/generalized/forward_recovery.jl` passed 7/7, covering a two-survey joint probability, scaled initial state, impossible observation, pre-messages and a nonzero origin. Evidence: `forward-recovery.log` and `forward-recovery.exit`.
- Started a full regression run on this iteration's source using `recovery-regression.log`, `recovery-regression.exit`, and `recovery-regression.done`; until the completion and exit records exist, no result is claimed. Any later source changes require another run.

## Iteration 4 — 2026-12-15

- Implemented a Taylor-jet LF backward interval operator for derivative-basis messages, with an overload using existing model transition infrastructure. This is infrastructure only; the model overload, rate regimes, high-order scaling, observation operators and recursion require further validation and work.
- `julia --project=. test/generalized/backward_arithmetic.jl` passed 92/92, including 84 fixed-LF adjoint comparisons with independently extracted forward coefficients. Evidence: `backward-recovery.log` and `backward-recovery.exit`. The run predates the model overload.
- The previous full suite completed with exit 0 (`recovery-regression.done`, `recovery-regression.exit`); it predates the backward interval changes and is not final acceptance evidence. A fresh full suite is required after all changes.

## Iteration 5 — 2026-12-15

- Added `backward_ratio` using log likelihood differences, including explicit zero-denominator handling. The focused backward suite now passes 95/95, including three ratio cases at extreme common scale (`backward-recovery.log`, `backward-recovery.exit`). Further adversarial cancellation and interval-model tests remain.
- Outstanding: backward observation operators and recursion, complete forward query/history and schedule semantics, smoothing, all five C2e reproductions, long-sequence scaling, computational assessment, and final validation and documentation. The acceptance checklist remains unchecked.
- A model-overload smoke invocation completed successfully (`backward-model-smoke.log`); it checks execution only, not numerical correctness. A fresh full suite was started with `recovery-regression-latest.log` and separate `.exit`/`.done` records; check those files for the result before relying on it.

## Iteration 6 — 2026-12-15

- Corrected observation-history likelihoods to use the unscaled expression mass once and its common log scale once; increments are now ratios of consecutive masses. Focused forward tests pass 9/9, including two history likelihood checks (`forward-recovery.log`, `forward-recovery.exit`).
- The in-progress `recovery-regression-latest` run started before this correction and cannot validate the current tree. A new final full-suite run remains required.

## Iteration 7 — 2026-12-15

- Added scale-preserving backward observation updates in `backward_likelihood.jl` for complementary occurrences, finite counts (including known removals), presence, absence, unrecorded surveys, branching, tips, ancestors, and terminal sampling, plus fixed hidden endpoints. Unsupported observations are rejected.
- Added and suite-included `backward_observations.jl`; its independent finite-state matrix adjoint checks passed 2,669/2,669 (`backward-observations.log`, `.exit`). This validates the sampled parameter grid, not all arithmetic, scaling, or integrated requirements.
- Extended forward schedule boundaries and added an initial analytical forward/backward recursion and smoothing implementation in `analytical_smoothing.jl`. An independent comparison of all five applicable C2e fixtures was started in `analytical-c2e.log`; inspect `.exit` and `.done` before claiming a result. It checks likelihood, invariance, forward and backward values, smoothed probabilities, means, variances, and medians at pre/post query times. It is not yet suite-included and convergence, quantiles, scaling, API coverage, and performance remain to be assessed.
- The earlier `recovery-regression-latest` completed with exit 0, but preceded the iteration 6 and 7 source changes. It does not validate the current tree.

## Iteration 8 — 2026-12-15

- Corrected LF transition nodes only when their computed value exceeds the admissible interval by at most `1e-12`, addressing observed near-one floating-point overshoot. Added exact zero/one expression simplifications and memoized Taylor-jet value/coefficient evaluation to prevent the symbolic derivative expansion from exhausting memory on integrated cases.
- The five non-cumulative C2e fixtures passed 1,301 independent finite-state comparisons (`analytical-c2e-current.log`, `.exit`, `.done`): likelihood, pre/post invariance, individual forward/backward coefficients and smoothed probabilities, means, variances, and medians. This run preceded the latest leaf-rescaling change, and acceptance requires rerunning, cutoff convergence, additional quantiles, comprehensive edge cases, and full-suite validation.
- A 1,100-event absence sequence initially underflowed despite outer rescaling. Pushing the factor into expression leaves corrected that benchmark; `analytical-scaling.log` records 3/3 passing. This one benchmark does not prove general long-sequence stability.
- Included the C2e and scaling tests in the full suite and extended the C2e tests to compare cutoffs 20 and 40 and the 5%, 50%, and 95% quantiles. The extended suite has not yet been run.
- Remaining: independent backward recursion API and all terminal/schedule edge cases, robust long-sequence backward/signed scaling, diagnostics and cost assessment, C2e rerun on current code, final full regression/precompilation/loading, and documentation. Acceptance remains incomplete.

## Iteration 9 — 2026-12-15

- Added a standalone `analytical_backward_filter`, used it in smoothing, added exact pre/post and same-time event indexing, and added forward population summaries. Same-time surveys, fixed endpoints, impossible endpoints, perfect terminal sampling and unsupported cumulative windows passed 15/15 in `analytical-schedule.log`; a separate static Poisson event-density and rejection test passed 4/4 in `analytical-schedule-current.log`.
- Backward basis nodes and coefficients now use BigFloat, preventing underflow of representable positive nodes and unequal scales. The 1,100-event test passed 5/5 for both forward and backward log likelihoods and an adjacent-state ratio (`analytical-scaling-big.log`). The extended five-fixture C2e test passed 1,594/1,594 on that representation (`analytical-c2e-big.log`), including cutoff 20 versus 40, pre/post messages, per-state probabilities, moments, and three quantiles.
- Added population-coefficient and extreme-scale marker tests; the focused marker test passed 45/45 (`marker-recovery-current.log`). A suite attempt `recovery-iteration9` failed because two earlier test assertions used the implicit BigFloat tolerance on values derived from Float64 log scales. The tests now specify `rtol=1e-14`. A fresh suite, `recovery-iteration10`, is in progress and predates the latest TreeSim test addition.
- Added a computational assessment script and preliminary runtime/allocation/error results to the verification register. The implementation plan and analytical likelihood documentation now include recovery status and scope limitations.
- Still required: TreeSim integration result, final full-suite run after all changes, final precompilation/loading and diff checks, audit of all D01–D11 and specification gates, and documentation of numerical limits. The larger 1,100-event benchmark and five fixtures are evidence for the cases tested, not a general stability proof.

## Iteration 10 — 2026-12-15

- The TreeSim-derived schedule exposed a terminal operator defect: forward terminal sampling collapsed the hidden PGF to a constant, losing the post-event distribution. Replaced that update with affine composition. The TreeSim comparison subsequently passed 38/38, including 36 population coefficients against the finite-state smoother (`analytical-schedule-treesim-fixed.log`).
- Added a standalone forward summary and backward cancellation diagnostic, improved marker arithmetic for log-scale differences beyond Float64's exponent range, and made backward ratios cancel the common log scale before evaluation. Absolute likelihoods now use BigFloat exponentiation, while log likelihood remains available.
- `recovery-iteration10` completed with exit 0, but started before the latest terminal, ratio and rate-regime changes and is not final validation. New constant/piecewise/callable interval comparisons are running in `analytical-rates.log`; inspect `analytical-rates.exit` before claiming a result.
- Added bounded-support endpoint quantiles and high-precision coefficient evaluation. These changes and the latest tests need a fresh complete regression run, precompilation, package loading and diff check. Explicit unsupported cumulative windows remain rejected; analytical cumulative smoothing and path sampling remain outside the recovery scope.

## Iteration 11 — 2026-12-15

- Added explicit rejection of cumulative records supplied directly to all three analytical entry points and added corresponding regression checks. Also added higher-precision endpoint coefficient evaluation and exact-support quantiles at probability one.
- `recovery-iteration11` failed three cumulative-rejection assertions because the test file was modified while that process was running, after it had loaded the previous library code. The new rejection methods were added after that process started. A fresh focused schedule run and computational assessment are in progress; a fresh full suite is still required on a fixed source snapshot.
- Pure-birth, pure-death, and combined piecewise/callable-rate comparisons passed 111/111 in `analytical-rates.log`; the TreeSim-derived full-distribution comparison passed 38/38 in `analytical-schedule-treesim-fixed.log`.
- Added a signed-cancellation regression across log scales separated by 1,000; focused backward arithmetic passed it. Backward ratios now cancel the common scale before division.

## Iteration 12 — 2026-12-15

- On the corrected source, `analytical-schedule-final.log` passed 172/172 checks, including explicit rejection of direct cumulative records, terminal/endpoint behavior, TreeSim conversion and constant, piecewise and callable interval comparisons. `analytical-assessment-final.log` records runtime, allocation, expression/derivative sizes, coefficient extraction cost and cancellation ratios for all five fixtures.
- Package precompilation and loading passed (`recovery-precompile.log`, `.exit`). A full fixed-source run is in progress under `recovery-final-candidate`.
- The source audit found an additional direct tip-operator edge case when the reconstructed lineage count is zero, plus a need to preserve elevated coefficient precision during signed scalar multiplication. These are not yet repaired or covered; the running suite must not be treated as final acceptance evidence.

## Iteration 13 — 2026-12-15

- `recovery-final-candidate` passed the full suite, but was superseded by two audit fixes: direct tip observations with zero reconstructed lineages now yield zero, and backward scalar multiplication retains elevated precision. Added a direct invalid-mark rejection check.
- Strengthened high-precision propagation and smoothing so a signed residual at log scale -1000 survives scalar multiplication, an LF interval and smoothing. `backward-precision-final.log` records 105/105 focused passing checks (including five severe-cancellation checks).
- Added explicit tests for two initial reconstructed lineages at a nonzero origin and for finite/infinite endpoint quantiles. These tests and the final source changes still require a fresh full-suite run, precompilation/loading and audit. Earlier success cannot be used as their evidence.

## Iteration 14 — 2026-12-15

- Source audit found that known removal counts attached to presence, absence or unconditional surveys were ignored. Both analytical observation directions now explicitly reject these combinations and validate detection/removal probabilities and statuses. Known removals remain supported for finite count observations.
- Added regression checks for those unsupported combinations. The `recovery-final` suite was started before this change; even if it passes, it is not final validation of the current source. A fresh run and precompilation are required.
- Added batch analytical coefficient extraction and a C2e total-variation upper-bound check: it compares states 0–20 and includes both remaining tail masses, so it covers the complete distribution without truncating the inference. This additional check has not yet been validated by a completed run.

## Iteration 15 — 2026-12-15

- The five-fixture C2e test now passes 1,642/1,642 on the current implementation (`analytical-c2e-fulltv.log`, `.exit`, `.done`). Its per-boundary TV upper bounds include the analytical and finite-state tails beyond state 20, and compare both pre/post distributions, in addition to likelihoods, messages, moments, quantiles and cutoff convergence.
- Current schedule and edge-case tests passed 194/194 (`analytical-schedule-unsupported.log`, `.exit`, `.done`), including explicit rejection of unsupported known-removal survey combinations and out-of-range survey probabilities.
- The previous `recovery-final` run passed before the last survey-validation and batch-extraction changes. A new full regression and precompilation/loading check are required before acceptance.

## Iteration 16 — 2026-12-15

- During the final audit, found that a zero backward message skipped observation-option validation. It now validates using a temporary basis message before returning zero; added regressions for invalid survey combinations with both nonzero and zero backward messages.
- The running `recovery-verified` process predates this small source change, so its result cannot be the final suite evidence. A fresh fixed-source suite and package check remain required.

## Iteration 17 — 2026-12-15

- Added a `k` argument to `backward_fixed_endpoint` so a total-population endpoint is converted to the appropriate hidden endpoint; totals below `k` yield an impossible terminal likelihood. Added three corresponding regression checks.
- The running `recovery-verified` suite predates this endpoint update and the zero-message validation fix. Its completion is useful historical evidence but cannot satisfy the final gate. A fixed-source rerun and package check remain required.

## Requirement-by-requirement audit

| Requirement | Source and validation evidence | Status |
|---|---|---|
| D01–D03 backward scales, sign and derivative stability | `backward_likelihood.jl`; focused `backward-precision-final.log` includes unequal scales, zero/negative likelihoods, cancellation, high orders, near-zero nodes, endpoint and ratios | Implemented and full suite passed |
| D04–D05 marker scaling and resolvent | `positive_likelihood.jl`; `marker-recovery-current.log` covers unequal scales, multiple markers, poles and individual population coefficients | Implemented and full suite passed |
| D06–D07 forward mass and impossible records | `positive_forward_filter`; two-survey joint-mass and impossible-record tests in `forward_recovery.jl` | Implemented and full suite passed |
| D08–D09 origin, reconstructed counts and messages | Forward/backward boundary and query records; nonzero origin, initial count two, same-time events and total-population tests in `analytical_schedule.jl` | Implemented and full suite passed |
| D10 unsupported records and ordering | Typed fallbacks and observation option validation; cumulative and unsupported survey rejection tests in `analytical_schedule.jl` | Implemented and full suite passed |
| D11 independent full-distribution validation | Five-fixture `analytical-c2e-converged.log`: 4,138 checks, including pre/post forward and smoothed TV bounds, likelihoods, messages, moments, quantiles, and 20/40 and 60/80 cutoff comparisons | Passed in final suite |
| Non-cumulative forward, backward and smoothing | `positive_likelihood.jl`, `backward_likelihood.jl`, `analytical_smoothing.jl`; finite-state adjoints, TreeSim, pure birth/death, piecewise/callable rates and Poisson benchmarks | Implemented and full suite passed |
| Likelihood invariance and scaling | C2e pre/post boundary checks and 1,100-event forward/backward scaling test | Passed in final suite |
| Computational assessment | `validation/analytical_recovery_assessment.jl`, `analytical-assessment-final.log`, verification register | Documented; timings are machine-specific and include compilation |
| Documentation and limitations | Implementation plan, verification register and analytical likelihood documentation; cumulative analytical windows, path sampling, lower-threshold and unsupported survey combinations documented | Updated |
| Full suite, precompile, loading, diff check | Candidate runs passed; new source changes require a fixed-source full run, package check and final diff check | Passed in final suite |

## Iteration 18 — 2026-12-15

- Strengthened the C2e audit to compare the entire forward-filtered distribution via a prefix-plus-tail TV bound at each pre/post boundary, separately from the smoothed distribution. It also compares backward likelihoods and absolute forward coefficients through state 20. This expanded test has not yet completed.
- `recovery-complete` was launched before this test change and therefore is not final evidence for the expanded suite. Package precompilation/loading completed successfully on the latest source; the complete regression suite must be rerun after the expanded test is verified.

## Iteration 19 — 2026-12-15

- Expanding backward comparisons through state 20 revealed cutoff-40 boundary bias in `recovery-complete.log` (for example, analytical 15.7130865 versus cutoff-40 15.7128483). The suite failed; this is not accepted as an implementation failure or a pass until cutoff convergence is checked.
- The C2e test now uses cutoff 80 for backward likelihoods through state 20 and independently compares cutoff 60 against 80 at each checked state. Forward and posterior TV checks continue to use the cutoff-40 reference with 20/40 convergence. `analytical-c2e-converged` is running with separate completion and exit records.
- The full suite must be rerun after the expanded convergence checks pass. No tolerance was loosened.

## Iteration 20 — 2026-12-15

- The strengthened five-fixture comparison passed 4,138/4,138 (`analytical-c2e-converged.log`, `.exit`, `.done`). Backward values are compared through state 20 against cutoff 80, with cutoff 60 versus 80 convergence at every checked state. Forward-filtered and smoothed whole-distribution TV bounds, pre/post messages, moments, quantiles, and cutoff 20/40 convergence are also checked.
- `recovery-complete` failed on the earlier cutoff-40 backward reference. The independently converged cutoff-60/80 result establishes why that reference was inadequate without loosening the analytical comparison tolerance. The full suite must now be rerun with the converged test.

## Final acceptance evidence — 2026-12-15

- `julia --project=. test/runtests.jl` completed with exit 0: **17,952/17,952** tests across 46 testsets. Persistent records: `recovery-final-converged.log`, `.exit`, `.done`. This run includes the 4,138-check cutoff-converged C2e comparison, all standalone backward arithmetic and observation tests, the 1,100-event scaling test, TreeSim and rate-regime comparisons, and legacy/multitype regressions.
- `julia --project=. -e 'using Pkg; Pkg.precompile(); using BDUtils; ...'` completed with exit 0 and printed `BDUtils loaded`: `recovery-package-complete.log`, `.exit`, `.done`. The source files predate this package check; subsequent changes were tests and documentation.
- `git diff --check` passes. Untracked recovery source, tests and documentation were also checked for trailing whitespace.
- The scoped acceptance criteria are satisfied. Deferred analytical cumulative windows, threshold observations, path simulation, positive matrix methods, unsupported known-removal presence/survey combinations, precision limits and computational growth are documented in `analytical_likelihoods.md`; they are not silently treated as supported.
