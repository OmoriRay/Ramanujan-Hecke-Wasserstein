# Sharp Wasserstein Bounds under Kesten-McKay Moment Constraints with Applications to Regular Graphs and Hecke Spectra

Paper 21 by omoriray. Preprint v1.0.0, 2026-12-29. [MIT license](LICENSE).

[Main edition](paper/main.pdf) | [Submission edition](paper/tlms-submission.pdf)

Each edition has 33 pages.

## Results

For laws supported on the spectral core, matching Kesten-McKay moments
through degree M gives sharp worst-case Wasserstein distance of order
1/M for every order from 1 to infinity. The paper also treats constant,
linear and exponential moment errors. With discrepancy alone, the
critical orders are 3/2 in angle and 3 in normalized trace.

At exact moment matching, a parity-restricted Christoffel kernel gives
the exact maximum two-sided tail mass, the one-sided formulas recover
both Moore bounds, and at fixed degree at least three exterior tails
first compete with the core at orders comparable to sqrt(M).

The graph application tracks the gaps remaining after spectral trimming.
For good Hecke operators at prime ell, the normalized bound on nonempty
full and new spaces is O(min(1, log(ell)/log(kN))) in weight k and level N.
Sharpness refers to suprema over moment classes. The applications give
upper bounds for individual spectra.

## Verify

Run from the repository root with Python 3.10 or later. Only the standard
library is needed.

```sh
python -B scripts/verify_certificates.py
```

Expected output

```text
PASS 91636 checks including 38 rejected mutations
```

The script uses exact arithmetic for polynomial identities, quadrature
certificates, graph walks and Hecke traces. It checks 183 good-index
coefficients against independently expanded Euler products. Numerical
diagnostics cover quantiles, critical logarithmic scales and the ambient
crossover. These finite tests cannot establish asymptotic rates. Mutation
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
