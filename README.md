# Sharp Wasserstein Bounds under Kesten-McKay Moment Constraints with Applications to Regular Graphs and Hecke Spectra

Paper 21 by omoriray. Preprint v2.0.0, 2026-12-29. [MIT license](LICENSE).

[Main edition](paper/main.pdf) | [Submission edition](paper/tlms-submission.pdf)

Each edition has 30 pages.

## Results

For laws supported on the spectral core, matching Kesten-McKay moments
through degree M gives sharp worst-case Wasserstein distance of order
1/M for every order from 1 to infinity. The paper also treats constant,
linear and exponential moment errors. With discrepancy alone, the
critical orders are 3/2 in angle and 3 in normalized trace.

### Exact matching through degree M

- **Tail transport.** Set m = floor(M/2), R = (q+1)/(2 sqrt(q)) and
  B(z) = K_m^[m](z,z), the diagonal parity-restricted Christoffel kernel.
  For 1 <= p < infinity, the largest L^p distance to the core among
  matching laws on [-R,R] is exactly
  `sup T_p = max_{1 <= z <= R} (z-1) B(z)^(-1/p)`.
  A positive symmetric quadrature rule attains it. The one-sided mass
  formulas also recover both Moore bounds.
- **Phase transition.** For fixed q >= 2 and p ~ c*sqrt(M) with c > 0,
  `M sup W_p^tr -> max(pi, 2c^2/e^2)`. The core and tail contributions
  meet at `c_* = e*sqrt(pi/2)`. The supremum is over the moment class.
- **Equal weights.** With kappa = 1-1/q, the minimum node count has
  order `M(1+kappa M)^2` uniformly for q >= 1. This gives linear growth
  at q = 1 and cubic growth for fixed q > 1.

### Spectral applications

For good Hecke operators at prime ell, the normalized upper bound on
nonempty full and new spaces is O(min(1, log(ell)/log(kN))) in weight k
and level N. This includes odd k >= 3 with chi(-1) = -1. At fixed
squarefree level and trivial character, a trace estimate of Jung-Sardari
gives lower bounds along a common subsequence of even weights. At the
critical orders, the bounds have size
`k^(-1/3)/(log k (log log k)^a)`, with a = 1/3 for angles at p = 3/2
and a = 2/3 for traces at p = 3.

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
PASS 108641 checks including 49 rejected mutations
```

The script uses exact arithmetic for polynomial identities, quadrature
certificates, graph walks and Hecke traces. It checks all 482 good-index
coefficients through 125 against independently expanded Euler products. It checks
264 tail cases at 76-digit precision, quadrature midpoints through
M = 1,000,000, 42 equal-weight constructions and odd-character traces.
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

The PDFs are written beside their TeX sources.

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
