# Sharp Wasserstein Bounds under Kesten-McKay Moment Constraints with Applications to Regular Graphs and Hecke Spectra

Paper 21 by omoriray. Preprint v5.0.0, 2026-12-29. [MIT license](LICENSE).

[Main edition](paper/main.pdf) | [Submission edition](paper/tlms-submission.pdf)

Each edition has 49 pages.

## Results in v5.0.0 (Theorems A--G)

For laws supported on the spectral core, matching Kesten-McKay moments
through degree M gives sharp worst-case Wasserstein distance of order
1/M for every order from 1 to infinity. The paper also treats constant,
linear and exponential moment errors. With discrepancy alone, the
critical orders are 3/2 in angle and 3 in normalized trace.

### Exact matching through degree M

- **Tail transport.** Set m = floor(M/2), R = (q+1)/(2 sqrt(q)) and
  B(z) = K_m^[m](z,z), the diagonal parity-restricted Christoffel kernel.
  For 1 <= p < infinity, impose both `lambda(|t| > 1) <= eps` and
  support in [-Z,Z] with 1 <= Z <= R. The exact maximum is
  `sup T_p^p = max_{1 <= z <= Z} (z-1)^p min(eps, 1/B(z))`.
  A symmetric quadrature rule attains it, mixed with the reference
  law when necessary. Without additional caps the optimizer reaches
  R at the finite-order threshold `p_sat(M,q) = (R-1) B'(R)/B(R)`.
  The one-sided mass formulas also recover both Moore bounds.
- **Uniform high orders.** The phase transition allows both q_M and p_M
  to vary. Write U_M = log(q_M)/2. If sqrt(M) U_M -> a and
  p_M/sqrt(M) -> c > 0, put x = min(a, 2c). Then
  `M sup W_p^tr -> max(pi, (x^2/2) exp(-x/c))`.
  For fixed q > 1 this reduces to `max(pi, 2c^2/e^2)`.
- **Equal weights.** With kappa = 1-1/q, the minimum node count has
  order `M(1+kappa M)^2` uniformly for q >= 1. This gives linear growth
  at q = 1 and cubic growth for fixed q > 1.

### Two-parameter phase diagram

The tail exceeds the core constant pi for c above the crossing.

| Scaled radius a | Crossing c_*(a) |
| --- | --- |
| 0 <= a <= sqrt(2 pi) | No finite crossing |
| sqrt(2 pi) < a < e sqrt(2 pi) | `a / log(a^2/(2*pi))` |
| a >= e sqrt(2 pi) | `e sqrt(pi/2)` |

### Spectral applications

For good Hecke operators at prime ell, the normalized upper bound on
nonempty full and new spaces is O(min(1, log(ell)/log(kN))) in weight k
and level N. This includes odd k >= 3 with chi(-1) = -1. At fixed
squarefree level and trivial character, **Theorem G** combines three
shifted Hecke traces before selecting an even weight k. The second
difference `U_j - 2 U_{j-2} + U_{j-4}` has derivative norm `8(j-1)`
and retains a moment discrepancy of at least order `k^(-1/3)`.
For windows of width K^delta with 1/6 < delta < 1/3, the signed
trace has level factor mu(N) on the newspace and +1 on the full space.
The remainder is O(K^(2/3-rho)) with rho = min(delta-1/6, 1/3-delta)/8.

For every sufficiently large X, each space has at least a constant
times X^(2/9-epsilon) even weights up to X for every epsilon > 0.
At each such weight, discrepancy and both trace and angular Wasserstein
distances are bounded below by a constant times k^(-1/3)/log k for all
1 <= p <= infinity. The weights may differ between spaces. For the
probability-normalized harmonic law against the semicircle the count
is at least a constant times X^(1/3).

For the bipartite LPS graph X^{5,13}, removing the two trivial eigenvalues
reduces trace W_infinity from 0.347165 to 0.081589 while discrepancy
increases from 0.038228 to 0.038395.

## Verify

Run from the repository root with Python 3.10 or later. Only the standard
library is needed.

```sh
python -I -S -W error -B scripts/verify_certificates.py
```

Expected output

```text
PASS 1036125 checks including 68 rejected mutations
```

The script uses exact arithmetic for polynomial identities, quadrature
certificates, graph walks and Hecke traces. It checks all 482 good-index
coefficients through 125 against independently expanded Euler products.
At 76-digit precision it tests 264 original tail cases and 576 constrained
cases across all three cap regimes. Further checks cover saturation,
the high-order optimizer, all three phase regimes, central-band Gaussian
quadrature, quadrature midpoints through M = 1,000,000, 42 equal-weight
constructions and odd-character traces. The script also checks the
three-trace identities, 34 single-window and 37 joint affine margins,
61,878 non-nearest comparisons and the Jacobian in (34) on two grids.
At delta = 0.19 all 45 signed differences have the predicted sign.
Full-space coefficients agree with oldform multiplicities term by term.
Level-one spectra give independent tests of the arithmetic bounds.
These finite tests cannot establish asymptotic rates. Mutation
tests run in memory and require the intended assertion to reject each change.

## Build the paper

Run both commands from the repository root with Tectonic installed.
The first build may need network access to populate its TeX cache.

```sh
tectonic paper/main.tex
tectonic paper/tlms-submission.tex
```

The PDFs are written beside their TeX sources. Figure 1 uses TikZ
when available. Cached Tectonic builds without PGF draw the same
vector paths directly through the PDF backend. Run
`node .github/check.mjs` for the complete offline release check.

## Classical inputs and AI assistance

The Hecke application uses Deligne (1974) for the Ramanujan-Petersson
bound and discusses Serre (1997) on Hecke equidistribution. The graph
examples use the Lubotzky-Phillips-Sarnak construction (LPS, 1988).
The paper gives the full references.

The sole human author, omoriray, directed the research framing, dependency
policy, audit gates, and final acceptance and takes responsibility for the
mathematics and conclusions. OpenAI (gpt-6.3-astra via Codex CLI) and
Gemini/Antigravity assisted with proof exploration, adversarial audits,
typesetting, and verification scripting.
