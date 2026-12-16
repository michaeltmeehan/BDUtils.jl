# Overnight development progress

Goal specification: [overnight_development_specification.md](overnight_development_specification.md)

## Starting checkpoint

- Branch: `feature/generalised-sampling`.
- Starting HEAD: `22991a35338b4814133d801edf4982d890741d90` (`Completed analytical recovery`).
- Starting worktree: clean; no pre-existing user modifications detected.
- Remote updates: none performed.

## Current iteration — Package A / R16 exact-occurrence joint paths

### Implemented

- Added `analytical_ffbs_sample` for an LF interval transition. It forms the previous-state conditional weights from the positive forward coefficient and the coefficient of `g'(z)^k g(z)^i`; it checks the mixture coefficient identity and exposes extraction controls. It now refuses unless all forward mass is included: `next` is not a valid support bound for an infinite-support process.
- Added `analytical_bffs_sample` using the propagated single-state PGF paired with the derivative-basis backward likelihood.
- Added `analytical_ffbs_pmf` and `analytical_bffs_pmf` to expose the normalized one-step conditional laws for finite support, so they can be compared directly with independent enumerations.
- Both APIs take an explicit RNG. Infinite-support FFBS/BFFS compute the remaining conditional weight from a complete forward coefficient or propagated backward likelihood. Tails over tolerance fail; nonzero-tail sampling requires explicit opt-in and returns the extraction limit, tail bound and approximation flag.
- Added `test/generalized/conditional_sampling.jl` and included it in `test/runtests.jl`.
- Added `analytical_sample_observation_outcome` for finite count, presence, absence and unrecorded survey outcomes, complementary occurrence outcomes, and genealogy tips. It returns sampled hidden/reconstructed detection counts, removal status, biological outcome class and post-event hidden state, with weights multiplied by the supplied backward likelihood.
- Added `analytical_bffs_trajectory_sample` for supported non-cumulative schedules. It samples the initial smoothed state, bridges between all observation/query times using analytical interval kernels and backward likelihoods, then samples recorded observation outcomes in chronological order.
- Added `analytical_ffbs_observation_outcome` and extended `analytical_ffbs_trajectory_sample` through instantaneous observations. It enumerates compatible pre-state/outcome weights from the forward PGF and recorded operator, uses the full post-state coefficient to bound extraction tails, and updates hidden and reconstructed lineages in reverse chronological order.

### Validation evidence

- `julia --project=. test/generalized/conditional_sampling.jl`: **39/39 passed** (current iteration). Includes 1,200 seeded Yule midpoint bridges in both directions compared with the analytic law and finite-state smoother, count-survey path consistency, genealogy-tip hidden/lineage shifts, and invalid occurrence mark/source rejection.
- `julia --project=. -e 'using Pkg; Pkg.test()'`: **14,914 tests passed** after the FFBS occurrence validation fix. This includes 4,138 independent C2e comparisons and 39 conditional-sampling checks.
- Added a two-time FFBS joint-distribution check against the independent Yule order-statistic/multinomial law using 1,800 seeded paths; all sampled paths satisfy the fixed terminal constraint and monotone population ordering.
- Added a matching two-time BFFS joint-distribution check against the same independent Yule order-statistic/multinomial law using 1,200 seeded paths.
- `julia --project=. test/generalized/conditional_sampling.jl`: **3,059/3,059 passed** with FFBS and BFFS two-time joint-law tests.
- `julia --project=. -e 'using Pkg; Pkg.test()'`: **17,934 tests passed** with the expanded conditional-sampling suite (3,059 checks) and 4,138 C2e comparisons.
- `julia --project=. -e 'using Pkg; Pkg.test()'`: **14,912 tests passed**, including 4,138 C2e comparisons and 37 conditional sampling checks.
- `julia --project=. -e 'using Pkg; Pkg.test()'`: **14,891 tests passed** after latent presence/absence outcome checks, including 4,138 analytical C2e comparisons and the conditional sampling/marker suites.
- `julia --project=. -e 'using Pkg; Pkg.precompile(); using BDUtils; println("BDUtils loaded")'`: passed.
- `git diff --check`: passed.
- `julia --project=. -e 'using Pkg; Pkg.test()'`: **14,907 tests passed** on the schedule-level FFBS/BFFS implementation, including 4,138 C2e comparisons and 32 conditional sampling/trajectory tests.

### Acceptance checklist — Packages A–I

| Package | Implemented functionality | Independent validation | Numerical tolerances / limits | Runtime and memory | Git checkpoint | Status / outstanding |
|---|---|---|---|---|---|---|
| A — R16 analytical conditional sampling | Partial: one-step kernels/PMFs, schedule-level FFBS/BFFS through supported non-cumulative observations, latent survey/occurrence/tip and deterministic genealogy outcomes | Yule bridge Monte Carlo in both directions vs analytic law and finite-state smoother; two-time FFBS and BFFS joint laws vs independent multinomial/order-statistic law; heterogeneous presence/count schedule two-time FFBS and BFFS joint CDFs vs finite-state bridge kernel (1,200 paths per direction, max error <0.09); FFBS latent count-survey removal outcome vs independent exact enumeration (250 draws; tail ≤1e-12); BFFS scheduled-survey removal frequency vs birth-death finite-state enumeration (600 paths; exact probability 0.16975, error <0.07); BFFS sampled-tip removal frequency vs independent genealogy kernel (400 paths; exact probability 0.4, error <0.08); same-seed full-path replay for FFBS and BFFS; count path and genealogy-tip consistency; direct latent-outcome enumeration; impossible terminal and observation records rejected; BFFS genealogy branching/ancestor/terminal lineage checks | Residual conditional mass is computed analytically; nonzero-tail approximation requires explicit opt-in and diagnostics; heterogeneous comparisons use 25×25 joint CDFs and a 95% Hoeffding/union-bound tolerance below 0.07; latent FFBS outcome check uses a 95% Hoeffding bound below 0.087 | Focused conditional suite 3,163 checks; latest full Pkg.test passed with 21,885 assertions | `c218cd3` | Incomplete: heterogeneous schedules across all event classes, exact-zero residual/support nuances, and broader event-class validation remain |
| B — R17 continuous-time conditional simulation | Partial: exact Yule and linear pure-death endpoint samplers; linear birth-death endpoint sampler with constant, piecewise-constant and callable rates; continuous paths with scheduled survey outcomes, fixed or PGF-distributed initial populations, and explicitly supplied state-preserving exact-time occurrence records | Pure-birth/death order-statistic laws; constant-rate birth-death midpoint law vs independently converged finite-state smoother; piecewise-rate birth-death midpoint law (250 seeded paths; max CDF error <0.10); callable/piecewise one-birth event-time CDF checks; 60 mixed survey paths satisfy record, removal and terminal constraints; 200 scheduled-survey paths match finite-state smoothed CDFs before and after the survey within 0.13; callable-rate birth-death midpoint CDF from 160 paths, maximum error 0.0121 against 95% DKW radius 0.108, finite-state cutoffs 30/50 differ by 7.4e-14; 50-to-1 pure-death and 30-to-1 birth-death bridges also pass rare-endpoint path checks | Waiting-time bisection reports bracket width; piecewise hazard integrals are exact and callable integrals use adaptive ODE solves; bounded survival roundoff corrections and BFFS endpoint tails are reported; piecewise and survey oracle cutoff CDF differences <1e-8; survey-path tail bound ≤1e-8 | Focused conditional suite 3,163 checks; latest full Pkg.test passed, 21,885 assertions; no separate allocation/peak-memory profile | `57e5c04` | Incomplete: state-changing continuous occurrences/genealogy events, rare endpoint stress for callable-rate bridges and broader callable-rate distribution checks remain. See [`rare-birth-death-endpoint-20261216.status.txt`](../../validation/rare-birth-death-endpoint-20261216.status.txt). See [`piecewise-birth-death-bridge-20261216.status.txt`](../../validation/piecewise-birth-death-bridge-20261216.status.txt), [`scheduled-survey-trajectory-20261216.status.txt`](../../validation/scheduled-survey-trajectory-20261216.status.txt), and [`rare-pure-death-endpoint-20261216.status.txt`](../../validation/rare-pure-death-endpoint-20261216.status.txt); [`continuous-state-preserving-occurrence-20261216.status.txt`](../../validation/continuous-state-preserving-occurrence-20261216.status.txt). |
| C — cumulative analytical inference | Partial forward filter: marker-valued LF composition with counters activated at window starts and extracted at closure, overlapping active windows, outcome selectors, exact count selection, scheduled survey operators, hidden occurrences with offspring 0/1/2 and reconstructed side-branch births, fixed-lineage propagation and scheduled genealogy point operators; exact backward likelihood for the state-preserving offspring-1 Poisson-count subcase via `backward_linear_event_count` | One-/two-marker coefficients vs direct marked transition coefficients; arbitrary monomial/resolvent source PGFs; pre-existing marker offsets; fixed-lineage and branching/tip cumulative schedules vs augmented finite-state reference; point-event marker increments; overlapping sample/birth-window final PMF; piecewise/callable-rate survey fixture; exact hidden birth/death likelihoods and final PMFs vs augmented finite state; reconstructed side-branch point operator; nonoverlap activation/extraction schedule vs exact Poisson law; 71 backward count/population coefficients vs augmented finite-state generator | Marker count support exact; population PGFs/messages untruncated. LF marker ODE defaults `reltol=1e-10`, `abstol=1e-12`; independent likelihood/PMF tolerances `2e-8` (genealogy and overlap), `2e-7` (time-varying), `2e-9` (occurrence), `1e-14` (side branch), `2e-10` (Poisson windows), `2e-12/2e-14` (Poisson backward absolute/relative) | Focused marker suite 481 checks; full suite 18,715 tests; broad scale/runtime/memory matrix not measured | `5f565f5` forward; `1e7ca8b` backward subcase; `7669b15` occurrence; `dc25df3` compact activation | Incomplete: general marked interval adjoints, backward counter activation/extraction adjoints, other occurrence source/outcome combinations, cumulative backward recursion/smoothing, seven-dataset analytical cross-backend checks |
| D — cumulative conditional trajectories | Partial elementary bridge: `homogeneous_poisson_cumulative_bridge_sample` conditions a static homogeneous Poisson event process on exact cumulative windows, enumerates segment-count allocations and samples event times; overlapping windows supported | Two-window allocation frequency vs exact Poisson segment weights; exact record reproduction and log likelihood; single-window uniform event-time distribution; deterministic RNG replay (12 focused checks) | Exact finite allocation enumeration capped at `max_allocations` (default 1,000,000); homogeneous constant event rate, fixed population/self-events only | Focused Poisson bridge suite 12 checks; full suite 18,715 tests; peak-memory/runtime scale matrix not measured | `7206356` | Incomplete: not integrated with BD population paths; no population-changing events, analytical FFBS/BFFS, general Doob transform, genealogy or schedule-level cumulative trajectory sampler |
| E — R18 integrated validation | All seven C2e fixtures now have executable coverage: analytical smoother comparisons for the five non-cumulative fixtures; positive cumulative forward-filter comparisons against independent finite-state references for both cumulative fixtures | Non-cumulative: likelihoods, coefficients, moments, quantiles and PMFs. Cumulative: overlapping-count and piecewise-birth/callable-sampling-plus-presence likelihoods and final PMFs vs augmented finite state; likelihood and smoothed-PMF convergence across cutoffs 20/40/80; 22 C2e cutoff checks | Existing non-cumulative fixture tolerances; cumulative log-likelihood/PMF tolerance `3e-8` (overlap), `2e-7` (time varying); C2e reference cutoff-tail/L1 tolerance `2e-7` | Focused C2e suite 4,160 checks plus marker suite 481 checks; warmed analytical/finite-state timings, allocations and process peak working set recorded; process peaks include package-load overhead | `db46142` | Incomplete: cumulative analytical backward/smoothing comparisons, conditional paths and broad stress cases across observation counts/frequencies remain |
| F — R26–R28 temporal aggregation | Mathematical text only | No new executable work | Not assessed | Not assessed | `22991a3` baseline | Not started |
| G — observation-domain extensions | Partial: known-removal presence, absence and unconditional survey operators added to analytical forward/backward recursion; threshold observations and additional demographic records remain outstanding | Six known-removal variants compared coefficient-by-coefficient and via backward adjoints against direct finite-state observation kernels (300 checks) | Exact constrained operator identities; no population truncation | Included in 18,715-test full suite; focused operator set 300 checks | Latest change pending | Incomplete: lower-threshold observations and additional compatible recorded demographic events remain |
| H — R22–R25 divided-difference backend | Mathematical text only | No implementation | Not assessed | Not assessed | `22991a3` baseline | Not started; gated on core completion/blocker |
| I — R29–R37 matrix backend | Mathematical text only | No implementation | Not assessed | Not assessed | `22991a3` baseline | Not started; gated on higher-priority work |

## Requirements still outstanding

- Package A has schedule-level FFBS/BFFS, supported instantaneous latent outcome sampling, and a distribution-level FFBS survey-removal check. It still needs broader finite-state joint path comparisons, seeded validation across heterogeneous observation schedules and event classes, broader initial/terminal constraint coverage, and complete support verification. Impossible terminal and survey records are explicitly tested.
- Packages A–I remain as summarized in the acceptance table; Package C is the next mathematical priority after the usable non-cumulative sampling and continuous-path milestones.
- Final acceptance requires full regression, package precompilation/loading, `git diff --check`, coordinated documentation updates and a consolidated report. No incomplete package will be marked complete.

## Research verification boundary

The evidence above is computational validation of the implemented analytical filtering, conditional transition/trajectory sampling and special continuous-time bridge APIs. Mathematical derivations in the Aim 1 specifications still require personal verification; no literature novelty assessment has been performed.

## Continued work — G known-removal scheduled operators

- Extended analytical forward and backward observation operators to known-removal presence, absence and unconditional (`survey` / `unrecorded_survey`) observations. The forward representation uses positive affine composition and derivative identities; the backward derivative-basis operators are the exact adjoints.
- Updated unsupported-combination checks so a known-removal status without a `removed_count` still fails explicitly.
- Compared six constrained records, hidden populations 0–4, and two reconstructed lineages against direct finite-state observation matrices. All **300** coefficient and adjoint checks passed; the full regression suite passed **18,274/18,274**.
- Lower-threshold operators and additional recorded demographic event domains remain outstanding.

## Continued work — E cumulative C2e fixture execution

- Added executable coverage for `overlapping_cumulative_counts` and `time_varying_rates`, the two C2e fixtures that were previously defined but omitted from the test suite.
- Their independent augmented finite-state log likelihoods match the persisted snapshots at cutoffs 20, 40 and 80 within `2e-8`; smoothed PMFs agree between cutoffs 40 and 80 within an L1/tail tolerance of `2e-7` at each eligible query time.
- `julia --project=. test/generalized/analytical_c2e.jl`: **4,160/4,160** passed (4,138 existing non-cumulative comparisons and 22 cumulative cutoff checks).
- This exercises all seven reference fixtures, but does not constitute an analytical cumulative backend comparison or complete R18 resource/trajectory matrix.
- `julia --project=. -e 'using Pkg; Pkg.test()'`: **18,296/18,296** passed. `julia --project=. -e 'using Pkg; Pkg.precompile(); using BDUtils; println("BDUtils loaded")'` and `git diff --check` passed.

## Continued work — C1/C3c marker-valued LF composition

- Added marker-series composition of positive rational population PGFs with the marker-valued LF transition parameters. The implementation uses exact bounded marker convolution for sums, products and powers; source resolvents use the finite geometric expansion around the marker-zero LF transition. Existing marker indices are preserved, and fixed-lineage `g'(z)^k` factors are propagated in the same marker algebra.
- Generalized `positive_marker_resolvent` to positive integer resolvent powers using the binomial coefficient identity for `(1-η(w)z)^(-q)`.
- Compared individual population/marker coefficients for arbitrary monomial-plus-resolvent input messages against direct marked transition coefficients, including two-marker compositions, pre-existing marker counts and a genealogy derivative factor. Focused marker suite passed **198/198**.
- `julia --project=. -e 'using Pkg; Pkg.test()'`: **18,412/18,412** passed before the active-window interval wrapper and scheduled-survey operator were added. Cumulative schedule filtering, backward likelihood recursion and smoothing remain outstanding; this milestone does not complete Package C.
- Added interval propagation directly from `CumulativeCountObservation` windows and the `positive_cumulative_forward_filter` schedule driver. Outcome-class and outcome-index selectors become bounded marker increments; full marker coordinates are retained across the schedule and each exact count is selected at its window close. Scheduled count/presence/absence/survey likelihoods apply coefficientwise; complementary exact occurrences increment each matching active window according to the realized offspring-0/offspring-1 outcome. Genealogy point records are rejected.
- The overlapping sample/birth-window case reproduces the independent augmented finite-state likelihood and final population PMF within `3e-8`; the piecewise-birth/callable-sampling C2e case with an intervening presence survey agrees in likelihood and final population PMF within `2e-7`; exact complementary occurrence likelihood and final population PMF agree within `2e-9`. Automatic piecewise breakpoint splitting is checked against explicit interval composition. Focused marker suite passes **311/311**.
- `julia --project=. -e 'using Pkg; Pkg.test()'`: **18,525/18,525** passed. Package precompilation/loading and `git diff --check` passed; status record: [`cumulative-forward-20261216.status.txt`](../../validation/cumulative-forward-20261216.status.txt). The current driver remains forward-only and keeps all marker dimensions for the entire schedule; genealogy point operators, non-complementary exact event records, backward recursion and smoothing remain open.

## Continued work — A heterogeneous schedule joint-law check

- Added two-time FFBS and BFFS joint-law comparisons for a birth–death process conditioned on later presence and count surveys and a fixed terminal population. The independent reference composes separately enumerated finite-state transition and observation kernels, then combines them with finite-state forward/backward messages.
- Each direction uses 1,200 seeded draws from precomputed analytical messages. The maximum difference between empirical and reference joint CDFs over the 25×25 grid is below `0.09`; Hoeffding's inequality with a union bound gives a simultaneous 95% tolerance below `0.07` for each reference grid.
- `julia --project=. test/generalized/conditional_sampling.jl`: **3,104/3,104** passed. `julia --project=. -e 'using Pkg; Pkg.test()'`: **18,527/18,527** passed. Package precompilation/loading and whitespace checks passed. Updated status record: [`conditional-joint-20261216.status.txt`](../../validation/conditional-joint-20261216.status.txt). Broader heterogeneous schedules and all event-class joint laws remain outstanding.

## Continued work — E warmed resource assessment

- Reworked `validation/analytical_recovery_assessment.jl` to warm analytical and finite-state fixture calls, then record the minimum elapsed time and allocation count over three calls. It now measures the two cumulative finite-state fixtures across cutoffs 20, 40 and 80 as well as the five analytical smoother fixtures and their coefficient extraction cost.
- On Julia 1.13.3, analytical smoother calls took 0.0118–0.134 s and allocated 9.1–112 MB; coefficient extraction took 0.0277–0.349 s and allocated 30.6–365 MB. Cumulative reference allocation rose from 2.6 to 29.4 MB for overlapping counts and 193 MB to 2.25 GB for the time-varying fixture across cutoffs 20–80. These are allocation totals, not peak resident memory.
- The run preserved analytical-vs-reference likelihood errors below `1.73e-14` and partial TV below `5.07e-15`. Full per-cutoff results are in [`overnight-resource-assessment-20261216.status.txt`](../../validation/overnight-resource-assessment-20261216.status.txt); methods and limits are recorded in the verification register.

## Continued work — A FFBS latent survey outcome law

- Added a seeded FFBS observation-outcome check for a count survey with unknown removal. Conditioning on fixed post-population two and a two-state forward message gives an independently enumerated removal probability of exactly `1/3`.
- Across 250 seeded samples, observed removal frequency was `0.30`; the test tolerance is `0.12`, above the 95% Hoeffding bound `0.087`. Every sampled record retained the observed count, the hidden removal matched the pre/post population difference, and the reported conditional tail stayed below `1e-12`.
- Focused conditional suite passed **3,108/3,108** and full `Pkg.test()` passed **18,531/18,531**. Full status record: [`conditional-latent-outcome-20261216.status.txt`](../../validation/conditional-latent-outcome-20261216.status.txt). This validates one survey law; broader latent event-class and heterogeneous joint-law coverage remains open.

## Continued work — C fixed-lineage cumulative propagation

- Added a `genealogy_k` keyword to marker interval propagation and `positive_cumulative_forward_filter`, forwarding the fixed-lineage derivative factor through every cumulative interval.
- Compared a one-lineage genealogical sampling model conditioned on one cumulative sample event against an independent augmented finite-state smoother at cutoff 30. Likelihood and final hidden-population PMF checks passed (18 assertions, `2e-8` tolerance); negative lineage counts are rejected.
- `julia --project=. test/generalized/marker_recovery.jl`: all testsets passed, including the new 18-check fixed-lineage case. Full `Pkg.test()` then passed **18,549/18,549**; package precompilation/loading passed as part of the run. `git diff --check` is recorded separately after the documentation changes.
- This adds fixed `k` only. Lineage-changing genealogy point records, cumulative backward recursion and smoothing remain incomplete. Details: [`cumulative-fixed-lineage-20261216.status.txt`](../../validation/cumulative-fixed-lineage-20261216.status.txt).

## Continued work — C cumulative genealogy point operators

- Extended the cumulative marker driver to accept a `GenealogySchedule`, apply branching/tip/ancestor/terminal point operators coefficientwise, update the lineage count after branching and tips, and increment matching active mechanism windows by the realized point-event offspring outcome.
- A schedule with one branching event and one sampled tip matches an independent augmented finite-state cumulative smoother for likelihood and final hidden-population PMF within `2e-8`. Direct tests check branching and both tip-removal marker transitions. Unknown event mechanisms, ambiguous simultaneous point events, and negative lineage counts are rejected.
- `julia --project=. test/generalized/marker_recovery.jl`: **353/353** passed. Full `Pkg.test()` passed **18,573/18,573** after the final mechanism/boundary validation changes; package precompilation/loading passed through the run.
- The added point-event coverage does not complete Package C: non-complementary exact occurrences, memory-efficient marker activation, cumulative backward recursion and smoothing remain open. See [`cumulative-genealogy-points-20261216.status.txt`](../../validation/cumulative-genealogy-points-20261216.status.txt).

## Continued work — E cumulative C2e analytical cross-backend checks

- Confirmed that both C2e cumulative fixtures now exercise the positive marker forward filter against the independent augmented finite-state implementation: overlapping sample/birth windows match within `3e-8`, and the piecewise-birth/callable-sampling fixture with a presence survey matches within `2e-7` for likelihood and final PMF.
- Together with the five non-cumulative analytical smoother fixtures and the cutoff-convergence checks, all seven C2e datasets now have analytical or reference-backend executable coverage. The cumulative comparisons cover forward likelihood and final PMF only; cumulative smoothing and conditional trajectories remain unimplemented.

## Continued work — E isolated cumulative peak working set

- Added a PowerShell/WMI process monitor and a `--finite` mode to the warmed assessment script so each of the six cumulative fixture/cutoff cases runs in a separate Julia process.
- Measured peak working sets were 0.988/1.005/1.009 GB for overlapping counts and 1.036/1.054/1.376 GB for the time-varying fixture at cutoffs 20/40/80. The time-varying cutoff-80 case had the largest peak; each includes Julia startup and package loading.
- Full output and reproduction command are in [`overnight_peak_working_set-20261216.status.txt`](../../validation/overnight_peak_working_set-20261216.status.txt) and [`measure_cumulative_peak_working_set.ps1`](../../validation/measure_cumulative_peak_working_set.ps1). This fills the fixture peak-memory measurement gap, but broader observation-count and recording-frequency stress matrices remain open.

## Continued work — D homogeneous Poisson cumulative bridge

- Added `homogeneous_poisson_cumulative_bridge_sample` for the static-population/self-event subcase. It supports multiple exact windows over one homogeneous Poisson process, enumerates feasible disjoint-segment counts with exact Poisson weights, samples uniform event times within constrained segments, and samples unconstrained gaps independently.
- The return value includes the event path, segment counts and exact log likelihood. Enumeration has a configurable `max_allocations` cap. All requested cumulative counts are reproduced exactly.
- Independent checks for a two-window overlap compare allocation frequency to the exact Poisson-weight probability `0.75`, compare the log likelihood to the direct two-allocation sum, and verify uniform event times; a single-window sample checks the Poisson likelihood and uniform order-statistic law. Focused test passed **12/12**; full `Pkg.test()` passed **18,585/18,585**, including package precompilation/loading.
- This begins Package D only. It does not handle population-changing events or general analytical FFBS/BFFS. Status details: [`cumulative-poisson-bridge-20261216.status.txt`](../../validation/cumulative-poisson-bridge-20261216.status.txt).

## Continued work — C3c marked forward composition

- Added `positive_marker_lf_compose`, which propagates each marker coefficient through a scalar LF transition and optionally applies the fixed-lineage `g'(z)^k` factor. Added population coefficient extraction helpers with scale retention.
- This API intentionally does not create marker increments: a scalar transition has no marked coordinates. Those require the outcome-resolved `transition_marker_series` path; general marked rational-PGF-valued composition is still outstanding.
- Added coefficient comparisons against `transition_coefficient`, direct coefficient convolution checks for the `g'(z)^k` factor, and population coefficient extraction checks in `test/generalized/marker_recovery.jl`; focused marker suite passed **82/82** (6 + 3 + 36 + 37).
- A proposed genealogy-generator comparison was rejected after identifying it used the unmarked transition generator and incorrect coefficientwise multiplication; the replacement test checks only the exact scalar PGF composition contract.
- Current commit `cae34be` passed the full regression suite: **14,880/14,880**; package precompilation/loading and `git diff --check` also pass.
- The initial test draft caught an incorrect model/oracle assumption and an incorrectly constructed scaled coefficient message; both were corrected before passing. No broad cumulative analytical filter claim is made.

## Continued work — C cumulative demographic occurrence outcomes

- Generalized cumulative exact-occurrence updates for hidden outcomes 0, 1 and 2 using the population PGF shift `z^offspring*M′(z)`. Removal filtering now distinguishes offspring 0 from retained offspring 1/2, and active windows increment by the realized outcome index.
- Added the reconstructed offspring-2 side-branch birth contribution `2kω zM(z)` under the documented ordered-lineage convention, and aligned the independent finite-state point operator.
- Hidden birth and death schedules each match the augmented finite-state log likelihood and final hidden-population PMF within `2e-9`; the reconstructed side-branch point matrix matches within `1e-14`. The focused marker suite passed **471/471** and the full regression passed **18,705/18,705**.
- Other exact-occurrence source/outcome combinations, cumulative backward interval propagation, marker activation/extraction adjoints and smoothing remain open. Full details: [`cumulative-demographic-occurrences-20261216.status.txt`](../../validation/cumulative-demographic-occurrences-20261216.status.txt).

## Continued work — C forward marker activation and extraction

- `positive_cumulative_forward_filter` now activates each bounded marker at its window start and extracts the exact count at closure. Closed coordinates leave intermediate messages; intervals with no open counters use ordinary LF propagation.
- Compact history messages expose `history_active_windows`; the final `message` is restored to the full input coordinate shape with every exact count selected.
- A nonoverlapping two-window, per-individual Poisson case with a gap before activation matches the direct likelihood `0.18*exp(-0.42)` within `2e-10`. The focused marker suite passed **481/481** and full regression passed **18,715/18,715**.
- The active marker algebra dimension is reduced, but broad runtime and peak-memory gains have not been measured. Backward marker activation/extraction adjoints remain open. Details: [`cumulative-marker-activation-20261216.status.txt`](../../validation/cumulative-marker-activation-20261216.status.txt).

## Continued work — R17 exact pure-birth bridge

- Added and exported `yule_endpoint_bridge_sample(rng, rate, horizon, terminal_population; initial_population=1)` for a Yule process conditioned on its terminal population. It supports every feasible nonnegative initial population, samples the exact order statistics of the conditional birth-time CDF and returns the event times and population path.
- Impossible zero-rate/zero-horizon endpoints are rejected. The sampler also rejects rate-horizon and time ranges outside the implemented Float64 inversion precision rather than returning corrupted times.
- Focused conditional suite passed **3,086/3,086** and the full regression suite passed **17,958/17,958**. Package precompilation/loading and `git diff --check` passed.
- This is a deliberately narrow R17 result. It does not implement the general Doob transform, conditional waiting-time survival inversion, birth-death bridges, piecewise/callable rates, or scheduled observation operators.

## Continued work — R17 pure-death endpoint bridge

- Added and exported `pure_death_endpoint_bridge_sample(rng, rate, horizon, initial_population, terminal_population)`. Given the endpoint, the extinct individuals' death times are sampled as order statistics from an exponential lifetime conditioned to occur before the horizon.
- The implementation checks feasible endpoint ranges, impossible zero-rate/horizon constraints, and Float64 time-resolution limits. It returns event times and the population path.
- Seeded intermediate-time checks match the independently derived truncated-exponential CDF. Focused conditional suite passed **3,082/3,082**; full regression passed **17,954/17,954** at that milestone. The later multi-initial Yule extension passed at **17,958/17,958**.
- General Doob-transform rates, waiting-time inversion, and the remaining R17 validation cases are still unimplemented.

## Continued work — R17 constant-rate birth-death Doob bridge

- Added and exported `birth_death_endpoint_bridge_sample` for a linear birth-death process with constant per-capita rates conditioned on a fixed endpoint. It evaluates endpoint likelihoods from analytical LF transition coefficients, samples conditional no-jump times from `exp(-qᵢ(v-t)) Lᵢ(v)/Lᵢ(t)` by bisection, and chooses birth/death events by their Doob-weighted rates.
- Root tolerance and achieved bracket width are reported. The sampler fails when the requested time resolution cannot be reached, endpoint likelihood is zero, or event limits are exceeded.
- Validated the midpoint smoothed population CDF against the independent finite-state smoother at cutoffs 30 and 50 (reference CDFs agree within `1e-8`); 350 seeded bridge paths agree within `0.09` maximum CDF distance. The focused conditional suite passed **3,094/3,094** and the full suite **17,966/17,966** after no-jump and event-limit checks. Package precompilation/loading and `git diff --check` pass.
- The independently validated distributional comparison is for constant-rate, endpoint-only linear birth-death. Piecewise/callable cases currently have path execution checks but lack independent distribution-level validation; genealogy and scheduled observations remain unsupported.
- Extended the same endpoint bridge to piecewise-constant rates (exact integrated exit hazard over rate segments) and callable rates (adaptive ODE integration). For callable and piecewise pure-birth bridges conditioned on exactly one birth, 300 seeded event times each match their independently derived CDF within `0.08` at a test time.
- Tightened LF transition solves and added a bounded survival roundoff correction up to `1e-10`; larger excesses fail, and the largest applied correction is reported. A breakpoint test caught and now covers a prior `2.7e-11` exceedance.
- Added a guard that treats `max_events` as an actual jump count, so zero-jump endpoint paths remain valid when the limit is zero. Focused conditional suite passed **3,098/3,098**; full regression passed **17,970/17,970**; package precompile/loading and whitespace checks passed.

## Continued work — R17 continuous paths with scheduled surveys

- Added and exported `analytical_birth_death_trajectory_sample` for a fixed initial hidden population with supported scheduled survey observations. Analytical BFFS draws the hidden endpoint at each observation/query boundary, continuous Doob bridges fill the intervals, and latent survey detection/removal outcomes are sampled using the subsequent backward message.
- Sixty seeded paths with a count observation, fixed terminal population and two query times satisfy the observed count, sampled hidden-removal update, requested times and endpoint constraints. Focused conditional suite passed **3,102/3,102**; full regression passed **17,974/17,974**.
- Mixed survey schedules currently have path-consistency checks, not distribution-level validation against the finite-state smoother. Continuous exact occurrences and genealogy schedules remain unsupported by this API.

## Continued work — R16 impossible-record and endpoint checks

- Added direct assertions that both trajectory samplers reject impossible fixed terminal populations, and that FFBS rejects a count record with zero analytical likelihood.
- Focused conditional suite passed **3,069/3,069**; full regression passed **17,944/17,944** after these checks.

## Continued work — BFFS genealogy event outcomes

- Extended the BFFS trajectory outcome sampler to support deterministic branching, ancestor and terminal genealogy records, in addition to sampled tips.
- Added path checks for each event class and its lineage-count update. Focused conditional suite passed **3,075/3,075**; full regression passed **17,947/17,947**.
- FFBS already handles these genealogy events through the joint pre-state/event sampler; heterogeneous joint-law coverage across all four genealogy event classes remains outstanding.

## Continued work — R17 scheduled-survey path distribution

- Compared sampled continuous paths conditioned on a count survey and fixed terminal population with independent finite-state smoother CDFs at query times both before and after the survey. The 200-path empirical CDFs passed the simultaneous 95% DKW band (test allowance 0.13); reference cutoffs 35/55 agree within 1e-8.
- Every path reproduces the recorded count and endpoint; reported BFFS tails stay at or below 1e-8. Approximation is explicitly enabled and exposed in returned diagnostics.
- Focused conditional suite passed **3,113/3,113**. Full `Pkg.test()` completed with exit code 0; 62 suite totals sum to **21,835 assertions** at that checkpoint. Details: [scheduled-survey-trajectory-20261216.status.txt](../../validation/scheduled-survey-trajectory-20261216.status.txt).
- R17 remains incomplete: state-changing occurrence/genealogy conditioning, callable-rate rare endpoints and broader callable-rate regime checks remain open.

## Continued work — A total-population trajectory states

- Extended `analytical_birth_death_trajectory_sample` with an optional initial reconstructed-lineage count and `total=hidden+k` on every state. Survey outcomes update hidden population while preserving the lineage count; continuous bridge states carry both quantities.
- Corrected boundary reporting so `:initial` represents the post-origin observation state and a final `:terminal` state is emitted after horizon observations. This fixes an origin-boundary state inconsistency discovered while validating the nonzero-lineage case.
- A fixed total-population endpoint with one lineage and a scheduled count survey passes across 50 seeded trajectories; each state obeys `total == hidden + k`. Focused conditional suite passed **3,116/3,116** (3m12s); full `Pkg.test()` passed with **21,838 assertions**.
- The separate continuous birth-death sampler still supports scheduled survey observations only. Sampled tips and lineage-changing genealogy records remain with the general analytical FFBS/BFFS trajectory APIs.

## Continued work — A finite-support BFFS extraction

- BFFS now checks the analytical propagated PGF degree and rejects max_next below a known finite support bound; a sufficient cap samples the exact law with zero omitted tail.
- Deterministic identity-transition tests cover population two at cap 2 (exact sample) and cap 0 (explicit failure). The focused conditional suite passed **3,118/3,118** in 4m39.1s; full `Pkg.test()` passed with **21,840 assertions**.
- Full regression remains to be run. Details: [`finite-support-bffs-20261216.status.txt`](../../validation/finite-support-bffs-20261216.status.txt).

## Continued work — A BFFS latent survey removal law

- Compared scheduled count-survey hidden-removal frequency from 600 seeded BFFS trajectories with direct enumeration over finite-state birth-death pre/post distributions and all compatible detection/removal allocations. The independent terminal-conditioned removal probability is **0.1697457469**; empirical error passed the 0.07 bound.
- All trajectories reproduced the recorded count and fixed terminal population. Focused conditional suite passed **3,121/3,121** in 3m27.0s.
- Full regression remains to be run. Reproduction and calculations are recorded in [`bffs-survey-removal-20261216.status.txt`](../../validation/bffs-survey-removal-20261216.status.txt) and [latent-removal-enumeration.jl](../../validation/latent-removal-enumeration.jl).

## Continued work — A BFFS sampled-tip removal law

- Compared BFFS latent removal for a scheduled genealogy tip against the finite-state tip kernel. Across 400 seeded paths, the empirical removal fraction passed a 0.08 band around the exact 0.4 probability; every path changed the lineage count from one to zero at the tip.
- Focused conditional suite passed **3,124/3,124** in 3m27.8s. Full regression remains to be run. Details: [`bffs-tip-removal-20261216.status.txt`](../../validation/bffs-tip-removal-20261216.status.txt).

## Continued work — A total populations in FFBS/BFFS paths

- Added 	otal=hidden+k to all pre/post snapshots in analytical FFBS and all state records in analytical BFFS. The field follows lineage changes at genealogical points.
- Sampled-tip checks verify the total invariant through the transition k=1 to k=0 for FFBS and across all 400 seeded BFFS paths. The focused conditional suite passed **3,128/3,128** in 3m29.8s; full `Pkg.test()` passed with **21,850 assertions**.
- Full regression remains to be run. Details: [`analytical-total-population-20261216.status.txt`](../../validation/analytical-total-population-20261216.status.txt).

## Continued work — A trajectory RNG replay

- Added exact replay checks for a BFFS Yule bridge and a scheduled-count FFBS trajectory. New RNGs with the same seed reproduce the complete state and latent-outcome records.
- The focused conditional suite passed **3,130/3,130** in 3m12.9s; full `Pkg.test()` passed with **21,852 assertions**. Full regression remains to be run. Details: [`trajectory-rng-reproducibility-20261216.status.txt`](../../validation/trajectory-rng-reproducibility-20261216.status.txt).

## Continued work — B rare pure-death endpoint

- Stress-checked a 50-to-1 pure-death bridge over one time unit, whose unconditioned endpoint probability is about 1.4e-13. The conditioned sampler returned 49 sorted event times strictly inside the interval and the exact initial/terminal states.
- Focused conditional suite passed **3,133/3,133** in 3m12.7s. Full Pkg.test passed with 21,855 assertions. Details: [`rare-pure-death-endpoint-20261216.status.txt`](../../validation/rare-pure-death-endpoint-20261216.status.txt) and [`full-regression-rare-pure-death-20261216.status.txt`](../../validation/full-regression-rare-pure-death-20261216.status.txt).
- General birth-death/callable-rate rare endpoints remain unvalidated.
## Continued work — R17 rare birth-death endpoint

- Added a seeded rare constant-rate birth-death bridge path check: conditioning 30→1 over one time unit has independent endpoint probability 1.1007969788860266e-8, and the sampled path contains the required 1 birth and 30 deaths with sorted interior event times and endpoint/inversion diagnostics.
- Focused conditional suite passed **3,138/3,138** in 9m55.4s. Full Pkg.test passed with 21,860 assertions. Details: [`rare-birth-death-endpoint-20261216.status.txt`](../../validation/rare-birth-death-endpoint-20261216.status.txt) and [`full-regression-rare-birth-death-20261216.status.txt`](../../validation/full-regression-rare-birth-death-20261216.status.txt).
## Continued work — R17 random initial population laws

- `analytical_birth_death_trajectory_sample` now accepts either a fixed integer start or a `PositiveForwardLikelihood` initial PGF. Random starts are drawn from the smoothed origin distribution conditioned on observations and terminal likelihood. `max_initial_population`, `tail_tolerance`, and `allow_approximation` govern extraction and are returned in diagnostics. Fixed-integer calls remain supported.
- A 100-path finite law supported on populations 1 and 3 was checked under a static process: all samples remained on support, frequency at population 3 was 0.58 against 0.60, omitted initial tail was zero, and each path had one terminal record. Focused conditional suite passed **3,145/3,145**; full Pkg.test passed with **21,864 assertions** (conditional summary 10m35.6s). Details: [`conditional_simulation.md`](conditional_simulation.md), with full regression evidence in [`full-regression-random-initial-r17-20261216.status.txt`](../../validation/full-regression-random-initial-r17-20261216.status.txt).
- R17 remains partial: continuous occurrence/genealogy paths, callable-rate rare endpoints and broader callable-rate regime checks remain open.
## Continued work — R17 callable-rate bridge distribution

- Added a seeded midpoint CDF check for a callable birth-death rate pair, lambda(t)=0.55+0.15t and mu(t)=0.25+0.10t, conditioned on a 2→2 endpoint. Across 160 paths, maximum empirical/reference CDF error was 0.01209; the independent finite-state references at cutoffs 30 and 50 differ by 7.4e-14. The 95% DKW radius is about 0.108, and the test allowance is 0.14.
- Focused conditional suite passed **3,147/3,147** in 5m14.8s. Full Pkg.test passed with 21,874 assertions. Details: [`callable-birth-death-bridge-20261216.status.txt`](../../validation/callable-birth-death-bridge-20261216.status.txt), [`full-regression-callable-birth-death-20261216.status.txt`](../../validation/full-regression-callable-birth-death-20261216.status.txt), and [`conditional_simulation.md`](conditional_simulation.md).
- R17 remains partial: continuous occurrence/genealogy paths, rare callable-rate endpoints and broader callable-rate regimes remain open.
## Continued work — R17 state-preserving exact occurrence

- Extended the continuous trajectory API to accept explicitly supplied unmarked offspring-one `ComplementarySampling` mechanisms and exact occurrence observations. Such a recorded event contributes its density and sampled latent outcome without changing the population; state-changing occurrence mechanisms are rejected.
- In the independent static two-individual example, a rate-0.2 hidden occurrence at t=0.5 has density 0.4. The sampled path returns the matching log likelihood, hidden source and offspring-one outcome, while all hidden states remain two. The reconstructed-source path preserves `k=1`, total population 3, and matches the exact event-density and competing-hazard likelihood.
- Focused conditional suite passed **3,156/3,156** in 8m46.4s; full Pkg.test passed with 21,878 assertions (conditional summary 10m24.2s). Details: [`continuous-state-preserving-occurrence-20261216.status.txt`](../../validation/continuous-state-preserving-occurrence-20261216.status.txt), [`full-regression-occurrence-path-20261216.status.txt`](../../validation/full-regression-occurrence-path-20261216.status.txt), and [`conditional_simulation.md`](conditional_simulation.md).
- R17 remains partial: unobserved and state-changing continuous occurrences, genealogy paths, rare callable-rate endpoints and broader callable-rate regimes remain open.
## Continued work — A exact-occurrence joint path law

- Added a heterogeneous two-time FFBS/BFFS path check around an exact hidden-source occurrence with offspring-zero/one outcomes. The independent oracle composes finite-state propagators and the direct event operator; cutoff 35/55 joint CDFs agree within 1e-8.
- 120 seeded paths per direction reproduce the occurrence and terminal record. Their joint CDFs are tested on a 56×56 grid with a 95% Hoeffding/union-bound radius 0.221 and tolerance 0.25. An exploratory 100-path reproduction measured maximum errors 0.0258 (BFFS) and 0.0251 (FFBS); finite-reference difference was 6.66e-16.
- Focused conditional suite passed **3,163/3,163** in 14m40.0s. Full Pkg.test passed with **21,885 assertions** (conditional summary 14m16.7s). Details: [`occurrence-joint-paths-20261216.status.txt`](../../validation/occurrence-joint-paths-20261216.status.txt) and [`full-regression-occurrence-joint-r16-20261216.status.txt`](../../validation/full-regression-occurrence-joint-r16-20261216.status.txt).
- R16 remains partial: joint-law validation across all observation classes/schedules and additional exact-support edge cases remain open.
## Continued work — R16/R17 lineage and occurrence paths

- Corrected FFBS genealogy outcome metadata so that tip and branching results report the post-event lineage count. Added two-time sampled-tip joint CDF checks for both sampling directions against independent fixed-lineage generators.
- Implemented continuous fixed-lineage bridges with the weighted generator, distinguishing side branches and hidden births. Added coefficient comparisons for k=1,2 against finite-state matrix exponentials and a 100-path midpoint check (maximum CDF error 0.0246).
- Extended continuous trajectories to explicit genealogy schedules and monitored offspring-zero/one complementary mechanisms. Monitored channels now contribute their no-event hazard even without reconstructed lineages. Independent genealogy matrix composition validates 60 sampled paths, and static mixed-removal likelihood and outcome frequencies are checked.
- Focused genealogy path checks passed 4/4 (41.5s), fixed-lineage coefficient check 1/1 (6.1s), and occurrence path checks 18/18 (35.2s). The earlier fixed-lineage milestone is checkpoint 8a20e13; full regression is running separately. Remaining: broader rate and rare endpoint checks, cumulative backward/smoothing and trajectory integration, and supplementary packages.

## Continued work — C4 and D functional smoothing and bridges

- Added a cumulative backward functional defined as the adjoint composition
  B_pre(M)=B_post(A M) of the marked forward operators. Population/count
  evaluation uses a monomial seed, so there is no population cutoff in
  smoothing. This is an operator representation; compact derivative-basis
  marked backward recursion remains outstanding.
- Added pre/post population and count smoothing, allocation probabilities,
  lineage-aware interval killing, and exact boundary-state BFFS. Added a
  continuous Doob bridge for ordinary mechanisms and overlapping windows,
  including count-only jumps. Continuous point observations and genealogy
  are not yet supported by that path interface.
- Focused tests passed 179/179 across static overlapping Poisson counts,
  changing populations with a survey, reconstructed genealogy, and a
  seeded conditional event-time inversion. Independent augmented finite-state
  likelihood and joint-probability comparisons use tolerances 2e-8 to 2e-7.
  See [focused evidence](../../validation/cumulative-functional-smoothing-20261216.status.txt)
  and [the interface documentation](cumulative_smoothing.md).
- A full regression started before source and test edits finished and
  failed with a mixed snapshot. Its stderr is preserved in
  [validation](../../validation/full-regression-lineage-mixed-snapshot-20261216.status.txt).
  A clean full regression is still required after the milestone is frozen.
### Cumulative scheduled path follow-up

The continuous cumulative bridge also samples scheduled survey removals
and exact hidden occurrences with their conditional weights. The latter
increment all matching active windows. Eleven focused checks passed,
including a seeded uniform event-time inversion, a survey removal and an
exact occurrence satisfying a count window. Reconstructed genealogy remains
unsupported in the continuous cumulative path sampler.

Both C2e cumulative fixtures passed the independent joint and marginal
comparisons; see [fixture results](../../validation/cumulative-c2e-fixtures-20261216.status.txt).

- Full Pkg.test on immutable archive `6c95226` passed **22,096 assertions**,
  including 3,189 conditional and 185 cumulative checks. The archive used
  the same TreeSim checkout via an absolute dependency path. See
  [full regression status](../../validation/full-regression-cumulative-6c95226-20261216.status.txt).

## Continued work — C3/C4 derivative basis, D FFBS and G thresholds

- Added marked derivative-basis interval and point adjoints, with exact
  truncated Taylor algebra for LF pullbacks, and reverse window-boundary
  operations in remaining-count coordinates. The cumulative smoother can use
  this backend with `backward_backend=:derivative`; the functional backend
  remains an independent comparison.
- Added cumulative FFBS boundary sampling, continuous scheduled/genealogy
  point outcomes and weighted side-branch bridges. Added a saturated positive
  threshold survey operator, including known removals, and a high-precision
  signed backward threshold adjoint.
- Focused checks and both C2e derivative comparisons passed. Measurements
  for the two C2e fixtures show no speed advantage for the derivative
  backend in these cold runs. See
  [focused status](../../validation/cumulative-backward-threshold-20261216.status.txt)
  and [resource status](../../validation/cumulative-smoothing-benchmark-20261216.status.txt).
- The [separate acceptance checklists](acceptance_checklists.md) track
  remaining work. Broad stress and mathematical review remain outstanding.

## Continued work — F temporal aggregation

- Implemented R26 moment formulas and expansions, R27 endpoint/conditional
  discrepancy experiments, and R28 exact-time, count and scheduled score
  comparisons. Added a heterogeneous two-window example, a 144-row table,
  two SVG figures and reproducible scripts.
- The 400-record information experiment estimated 0.01518 nats of endpoint
  information lost by retaining only counts (SE 0.00103). Scheduled
  misspecification is assessed separately; the grid pseudo-true occurrence
  rate was 0.52 for a generating rate of 0.5.
- Focused aggregation tests passed 18/18. See
  [experiment status](../../validation/temporal-aggregation-20261216.status.txt)
  and [method and limits](temporal_aggregation.md).
- The full archive regression at 04b86b7 failed on an obsolete threshold
  rejection assertion. The assertion now checks the supported likelihood;
  see [regression status](../../validation/full-regression-threshold-legacy-20261216.status.txt).

## Continued work — E resource matrix and B rare callable bridges

- Added isolated stress workers with 180 second and 2 GiB working set limits.
  The two-observation variable-rate case and two single-observation constant
  cases agreed with converged finite-state likelihoods and PMFs. Six longer
  cases exceeded memory; another exceeded time. A final worker encountered
  a transient precompilation error during concurrent development. These
  limits prevent treating the analytical representation as uniformly cheap.
- Resource logs: [variable schedules](../../validation/integrated-stress-20261216.log)
  and [small schedules](../../validation/integrated-stress-small-20261216.log).
  Allocations are cumulative; process working sets include Julia and loading.
  First timings include compilation; warm timings do not isolate every
  compilation cost. The logs record extraction costs and representation sizes.
- Added a rare callable pure-birth endpoint test using the independent
  time-changed Yule order-statistic law. All 8 checks passed.
- Archive 2ea1348 passed 9,926 assertions before stopping at an undeclared
  Statistics test dependency. The test target now declares it. Precompilation
  succeeded; see [failed regression status](../../validation/full-regression-statistics-legacy-20261216.status.txt).

## Continued work — H and I experimental positive representations

- Added positive divided differences, LF and joint marked propagation,
  point operators, cumulative backward recursion and smoothing, and
  analytical population extraction. Compared with derivative, enumeration,
  marked coefficient and finite-state references: 3,707 basis checks and
  518 marked checks passed before the additional FFBS check.
- Added positive matrix realizations, interval and Riccati propagation,
  reporting automata, survey and genealogy updates, single marked lifts,
  Kronecker smoothing and phase sampling. The focused matrix suite passed
  4,338 checks. Resource limits reject oversized realizations.
- The matrix backend excludes general overlapping matrix marker propagation.
  Hybrid compression remains provisional. See the
  [divided basis](positive_divided_differences.md) and
  [matrix](positive_matrix_realizations.md) domain notes.
- The [growth benchmark](../../validation/positive-growth-20261216.log)
  completed 14 workers. Six distinct surveys produced 64 matrix states,
  1,631 divided terms and 64 derivative terms; identical surveys had seven
  derivative terms. Exact rational Hankel determinants checked the lower
  bounds. See [growth status](../../validation/positive-growth-20261216.status.txt).
- Added a seeded three-regime aggregation recovery study with count fits,
  midpoint errors and coverage, and removal times. All 6,000 simulated
  records were used. The independent static midpoint oracle passed 41 checks.
  See [recovery status](../../validation/aggregation-recovery-20261216.status.txt).
- Rare callable birth-death bridges also passed four time-change checks.
  The combined rare callable suite passed 12/12.
- Cumulative stress checks at populations 1, 2, 4 and 8 passed after
  refining the finite-state cutoffs. The overlapping case exceeded the
  2 GiB limit. See
  [cumulative stress status](../../validation/cumulative-stress-20261216.status.txt).
- Six high precision stability cases passed, including near coincident
  nodes, rare detection, high order and near critical propagation. See
  [stability status](../../validation/positive-stability-20261216.status.txt).

## Regression and rare cumulative trajectories

- Archive `7e2f003` passed all 33,456 regression assertions; see
  [regression output](../../validation/full-regression-positive-7e2f003-20261216.err.log).
- Archive `4ead6a8` stopped after 9,999 passing assertions because the
  aggregation recovery script imported undeclared `Printf`. The test target
  now declares it. See [failure status](../../validation/full-regression-4ead6a8-20261216.status.txt).
- Added a callable rare cumulative trajectory test with a removing survey.
  Its independent joint law covers survey removal and event side. All 43
  assertions passed under a 2 GiB working set cap; observed peak was
  1,088,057,344 bytes. See [test output](../../validation/rare-cumulative-callable-20261216.log).

## Final verification

- Archive `6521e1f` passed `Pkg.test()` with 33,546 assertions, including the
  rare cumulative test and aggregation recovery checks.
- Precompilation, package loading and the full checkpoint diff check passed.
  See [final status](../../validation/final-verification-20261216.status.txt)
  and [full regression output](../../validation/full-regression-6521e1f-20261216.err.log).
- Subsequent commits update documentation and verification records only.
## Independent calibration and repeated presence compression

- Added complete individual histories and independent pruning for terminal
  Yule trees and mixed birth, death, serial sampling and terminal surveys.
  Each regime used 200 histories. Posterior rank KS statistics were at most
  0.063 and joint event differences were -0.025 and 0.01.
- Added 400-history cumulative calibration with overlapping windows and an
  intervening removing survey. The derivative backward filter evaluates
  population constraints using perfect non-removing surveys. Eight focused
  comparisons checked these likelihoods against smoothing and finite state.
- The earlier forward-expression calibration exceeded the memory cap for
  some records. The backward approach completed under the cap. See
  [calibration status](../../validation/calibration-and-compression-20261216.status.txt).
- Added exact compression for groups of identical independent non-removing
  presence surveys on a static population. The grouped matrix passed 201
  checks. Eight identical surveys used 9 phases versus 256 in the expanded
  construction. General dynamic compression remains provisional.

## Recorded demographics and independent comparisons

- Added population-only fully recorded binary demographic mechanisms to
  analytical forward/backward filters and the finite-state smoother.
  The focused test passed 51 checks. Genealogy, nonbinary mechanisms and
  continuous paths remain outside this extension.
- The [Manceau equation comparison](../../validation/manceau-equations-20261216.log)
  matched absolute likelihoods and tested population probabilities after
  aligning ancestor multiplicity. A positive-forward attempt exceeded 2 GiB,
  so the successful comparison uses backward constraints.
- [Rare mixed bridges](../../validation/rare-mixed-bridges-20261216.log)
  covered 40 paths each under callable and piecewise rates. Maximum population
  CDF error was 0.1251 and log-likelihood discrepancy below 2.5e-10.
  The survey-removal posterior exceeded 0.998 in both cases.
- [Presence measurements](../../validation/presence-backend-comparison-20261216.log)
  compared three representations over nine static scenarios. A separate
  [512-bit derivative run](../../validation/presence-derivative512-20261216.log)
  reduced rare-case cancellation.
- The [internal derivation review](mathematical_review.md) records arguments
  for R01–R39. Independent human review and novelty assessment remain open.

## Final regression and expanded cumulative stress

- Archive `2ca4286` passed 33,806 regression assertions. Precompilation,
  loading and the original-checkpoint diff check passed. See the
  [verification status](../../validation/final-verification-2ca4286-20261216.status.txt).
- Eight additional overlapping-window cases passed with populations 1–24,
  counts 0–3 and heterogeneous scheduled reports. The derivative-backward
  likelihoods and constrained population probabilities were checked against
  independent finite-state smoothing. Reference cutoff refinement differed
  by at most 1e-7 in log likelihood. See the
  [measurements](../../validation/cumulative-backward-stress-20261216.log).
- The stress cases used piecewise rates, a 180-second limit and a 2 GiB
  working-set limit per worker. All eight completed. General dynamic
  compression, nonbinary recorded events and independent human review
  remain outside the verified domains.
