# Exact Phase Diagrams for Tsallis Entropy, Rényi Entropy, and Costa Rényi Entropy Power Concavity along the Heat Flow

This repository contains the manuscript and full four-layer machine verification suite accompanying the paper:

> **Exact Phase Diagrams for Tsallis Entropy, Rényi Entropy, and Costa Rényi Entropy Power Concavity along the Heat Flow**  
> Lluís Eriksson (December 2026)

## Summary of Main Results

For smooth $\alpha$-admissible solutions of the linear heat equation $\partial_t u = \Delta u$ on $\mathbb{R}^n$ (and weighted Riemannian manifolds with $\operatorname{Ric}_{m,n}(L) \ge 0$):

1. **Complete Exact Tsallis Phase Diagram (all $n \ge 1$, zero gap):** $S_\alpha''(u_t) \le 0$ universally on $\mathbb{R}^n$ iff $\alpha \in [\alpha_{\mathrm{T}}^-(n), 3]$ ($n \ge 2$) and $\alpha \in (0, 3]$ ($n = 1$), where $\alpha_{\mathrm{T}}^-(n) = \frac{2(n-1)^2}{2n^2+1}$. Dimension-free regime: $[1, 3]$.
2. **Exact Lower Rényi Threshold (all $n \ge 1$) and Complete Zero-Gap Rényi Intervals ($n \in \{1,2,3,4\}$):** Via the Two-Scale Escort-Weight Dilution Lemma, $h_\alpha''(u_t) \le 0$ for $\alpha \in (0, 1]$ iff $\alpha \ge \alpha_{\mathrm{T}}^-(n)$. Complete exact intervals: $(0, 3]$ ($n=1$, resolving Question 2 of Wu, Yu, and Guo 2025 for $k=2$), $[2/9, 3]$ ($n=2$), $[8/19, 3]$ ($n=3$), $[6/11, 3]$ ($n=4$).
3. **Unique Shannon Rigidity for Costa's Classical Entropy Power:** In every fixed dimension $n \ge 1$, $\frac{\mathrm{d}^2}{\mathrm{d}t^2}\exp(\frac{2}{n} h_\alpha(u_t)) \le 0$ holds universally iff $\alpha = 1$.
4. **Complete Dimension-Free Classification (all $n \ge 1$, zero gap):** $h_\alpha''(u_t) \le 0$ universally across all $n \ge 1$ iff $\alpha \in [1, 2]$, and $\frac{\mathrm{d}^2}{\mathrm{d}t^2}\exp(\frac{\beta}{n} h_\alpha(u_t)) \le 0$ iff $\alpha \in [1, 2]$ and $\beta \le 2(2-\alpha)$.
5. **Sharp Dimension-Dependent Exponents and Non-Asymptotic Envelope:** Closed-form 1D SOS exponent $\beta_{\mathrm{SOS}}(\alpha, 1) = \frac{4}{3} - \frac{2\alpha}{9} + \frac{4}{9}\sqrt{2\alpha(3-\alpha)}$, closed-form standard Bochner bound $\beta_{\mathrm{Bochner}}(\alpha, n)$, non-asymptotic envelope $2 + \frac{4}{\sqrt{n}+3} \le \alpha_{\mathrm{R}}^+(n) \le \min(3, 2 + \frac{3}{n^{1/3}} + \frac{3}{n^{2/3}})$ for all $n \ge 5$, and exact Barenblatt transition between $n=31$ and $n=32$ at $\alpha = 3$.
6. **Weighted Riemannian Manifolds:** Every sufficiency theorem extends verbatim to complete weighted manifolds with $\operatorname{Ric}_{m,n}(L) \ge 0$ upon replacing $n$ by $m$.

## Repository Structure and Four-Layer Verification

| Layer | Files | Command | What is Certified |
|---|---|---|---|
| **Layer 1: Zero-Float Exact Rational** | `verify/verify_zero_float.py` | `python3 verify/verify_zero_float.py` | AST-audited `(0,0,0)` zero-float script; 209 exact `fractions.Fraction` checks (SOS identities, 26-term and 38-term positive-coefficient polynomials, Student-$t$/Barenblatt formulas, rational interval proof of $e^{-1/2} > 1/2$). |
| **Layer 2: 50-Digit High-Precision** | `verify/hp_check.py` | `python3 verify/hp_check.py` | 36 `mpmath` 50-digit checks (radial quadratures to $>35$ digits, finite-$t$ heat-flow convexity witnesses, two-scale dilution, $C^\infty$-smoothed Barenblatt witness). |
| **Layer 3: Adversarial Test Suite** | `tests/test_concavity.py` | `pytest -W error -v` | 8 tests including adversarial negative controls across phase boundaries and AST/domain guards. |
| **Layer 4: Lean 4.36.0 (`Init`-only)** | `lean/RenyiTsallisHeat.lean`, `lean/AuditAxioms.lean` | `cd lean && lake build RenyiTsallisHeat && lake env lean -DwarningAsError=true AuditAxioms.lean` | Zero `Mathlib`, `-DwarningAsError=true`, 0 `sorry`/`admit`/`native_decide`, 29 formally proved algebraic theorems with axioms strictly inside `{propext, Quot.sound}`. |
| **Manuscript** | `paper/main.tex`, `paper/main.pdf` | `cd paper && pdflatex main.tex` | Full self-contained mathematical paper (zero LaTeX warnings/overfull/underfull). |

## License

Released under the [MIT License](LICENSE).
