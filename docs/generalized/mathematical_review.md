# Aim 1 mathematical review

This review checks the algebra in the specifications. It is an internal review
of the derivations. Independent human verification and a literature priority
assessment remain separate tasks. Numerical evidence is indexed in the
[research result register](research_result_validation.md).

## Core results

| Results | Argument and conditions |
| --- | --- |
| R01–R03 | For one individual, summing the replacement increments gives `Q = sum a(E[z^K w^J] - z)`. Acting on the population monomial multiplies this by `n z^(n-1)`. The forward PGF equation and the backward first-event equation follow with opposite time derivatives. Nonexplosion and interchange of sums and derivatives are required. |
| R04–R05 | For binary replacement the backward equation is Riccati. Writing `G=u/v` with the specified two by two linear system gives the quadratic by the quotient rule. The coefficient of `z^n` in `G^a` follows by choosing the `j` nonconstant factors and expanding the negative binomial series. Composition uses chronological projective matrix multiplication. |
| R06–R08 | For a survey, expanding the individual marked PGF by detection count gives the binomial kernel, including the removal count. Exact events use intensity kernels. Matrix composition sums over intermediate states, and marker extraction retains the joint count when windows overlap. These operators preserve absolute density scales only when all rescaling factors are restored. |
| R09–R10 | Mark each descendant by whether it leaves a genealogical sample. Substitution of the no-sample probability into the single-founder PGF gives the thinning formula. Conditioning on at least one sampled descendant divides by `1-p*`, which must be positive. The reconstructed rates condition on future sampling, with no additional complementary record. |
| R11–R12 | Each reconstructed lineage admits two assignments for a silent daughter at a side birth. The hidden birth weight is `lambda i` and the side-branch weight is `2 lambda k`. The diagonal retains excluded event hazards. Differentiating `g_z^k M(g)` gives the compatible generator. Fixed branching densities use the specified ordered assignment convention. |
| R13–R15 | Rational composition, differentiation and multiplication preserve rationality at regular extraction points. Differentiating `g_z^k g(u)^i` gives the finite derivative basis. The smoothing denominator is the sum of `M_i L_i`; differentiating `M(uz)` gives the corresponding moments. Unresolved counts require pairing matching allocations. Closure alone gives no bound on evaluation cost. |
| R16–R17 | Multiplying the conditional kernels cancels adjacent forward or backward normalizers and recovers the path law. The Doob rate ratio follows by differentiating the transformed transition kernel at zero elapsed time. The no-jump formula follows from `d log L_i/dt` and the diagonal generator. State-neutral events must be treated separately unless they change a count coordinate. Ratios require positive conditioning likelihood. |
| R18 | Seven fixtures, independent operator references, seeded bridges and complete-history pruning calibration provide numerical evidence. The [calibration status](../../validation/calibration-and-compression-20261216.status.txt) records the additional mixed and cumulative experiments. Capped stress failures limit the performance conclusions. |

## Supplementary results

| Results | Argument and conditions |
| --- | --- |
| R19–R21 | The chain rule maps a derivative of order `d` to order at most `d+d_U` at each output base. Repeated presence updates can double bases. In the static example, distinct subset products produce distinct poles with nonzero residues. A nonnegative finite derivative mixture for `1-q^i` would need constant mass one at base one to attain its limit, contradicting its values below one. This argument assumes bases in `[0,1]`. |
| R22–R23 | Complete homogeneous polynomials give confluent divided differences, including zero nodes. Replacing nodes one at a time gives a sum of node differences times higher divided differences. For the presence operator the affine node differences and scalar differences are nonnegative. Product and composition rules preserve positivity at admissible nodes. Joint marked extraction requires nonnegative marker series for the factors being extracted. |
| R24–R25 | The resolvent composition identity follows by factoring `1-b g(z)` and expanding the resulting linear fraction. Positive sums and products remain in the stated expression class. Pairing divided differences term by term with a convergent forward series gives the likelihood and posterior PGF. The claim does not cover arbitrary rational priors. |
| R26–R28 | Integrating the expected continuous population gives the count mean. Expanding exponentials gives the stated second-order discrepancies. The coupling bound separates multiple clock marks from marks on a potential demographic tree with demographic changes. The union bound applies to independent founders. Conditional TV requires positive evidence in both models. The endpoint result gives no bound on tree densities. The numerical study records its grid and truncations. |
| R29–R31 | A nonnegative matrix power expands into products of entries. The divided-difference upper bidiagonal realization counts paths with exactly `j` upward steps. For LF propagation, the resolvent series defines `g(T)` and `g'(T)` when it converges. The occurrence and survey lifts follow by extracting the specified polynomial coefficients. Spectral conditions and event conventions remain essential. |
| R32–R33 | Reporting automata sum probabilities over accepted paths; saturation gives a threshold. Order invariance is needed when survey individuals have no observed order. Single-window block lifting gives finite coefficient closure. General overlapping matrix markers remain provisional, particularly across intervening point operations. |
| R34–R36 | For `Tdot=Q(T,t)`, the derivative commutes with the current `T`, so `d(T^i)/dt=i T^(i-1) Q(T,t)`. The vector equation supplies the `k Q'` term. Matrix smoothing follows by summing `M_i a' T^i b`. The phase construction scales by `v=(I-R)^-1 g`; positive phases have normalized transition and absorption probabilities. It requires a nonnegative forward realization and a subcritical product. |
| R37–R39 | The static distinct-pole example requires at least as many dimensions as poles of the rational generating function. Equal probabilities allow grouping surveys by the number still undetected. The binomial transition gives the compressed realization documented in the matrix notes. The benchmark checks that special case. General hybrid compression and broad stability guarantees remain open. |

## Review boundaries

The source specifications retain their stated assumptions. In particular,
the static compression proof assumes independent non-removing surveys on an
unchanging population. It does not justify grouping surveys across demographic
intervals. Finite numerical agreement cannot prove a general closure theorem,
and the measured resource caps do not certify error bounds for arbitrary data.
The [literature comparison](aim1_literature_comparison.md) records related work
and limits the novelty claims.
