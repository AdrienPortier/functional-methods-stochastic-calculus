# Functional Methods in Stochastic Calculus

**Adrien Portier**

> [!NOTE]
> This repository is an exploratory attempt at a unified functional formalization of stochastic calculus and related analytical tools, shared as an open set of working notes. Feedback, critiques, and corrections are welcome.

Three interconnected volumes of working notes built around three analytical primitives — stochastic sewing germs $A_{s,t}$, the infinitesimal increment functional $\Lambda_s[g]$, and weighted evolution operators $\mathcal{L}^M$ — with an explicit dictionary to classical Itô, Lévy, Markov, and free-probability notations. Each chapter pairs conceptual exposition with worked examples, guided exercises, hints, and solutions.

| Volume | Title (PDF) | Chapters | Pages |
| :---: | :--- | :---: | ---: |
| [I](PDFs/Volume%20I%20-%20Foundations.pdf) | [Foundations](PDFs/Volume%20I%20-%20Foundations.pdf) | 8 | 114 |
| [II](PDFs/Volume%20II%20-%20Operators%2C%20Duality%2C%20and%20Nonlinear%20Analysis.pdf) | [Operators, Duality, and Nonlinear Analysis](PDFs/Volume%20II%20-%20Operators%2C%20Duality%2C%20and%20Nonlinear%20Analysis.pdf) | 10 | 100 |
| [III](PDFs/Volume%20III%20-%20Noncommutative%20Calculus%20and%20Random%20Matrices.pdf) | [Noncommutative Calculus and Random Matrices](PDFs/Volume%20III%20-%20Noncommutative%20Calculus%20and%20Random%20Matrices.pdf) | 5 | 68 |

## What You Can Build with This Framework

Beyond unifying notation across Itô calculus, Lévy jumps, Markov resolvents, and random matrices, working through these notes equips you to derive and implement concrete numerical and analytical techniques on everyday stochastic problems — for instance:

- **Exact moments of path time-averages** (*Vol. I, Ch. 4–5*): represent $E[A_T^n]$ (for $A_T = \frac{1}{T}\int_0^T S_t\,\mathrm{d}t$) as a $5\times 5$ matrix exponential $\exp[T\mathbf{L}]$, staying exact to $10^{-16}$ in $\approx 0.1\,\mathrm{ms}$ across all $r \to 0$ where classical closed-form divided-difference formulas suffer catastrophic $0/0$ cancellation.
- **Regime-switching term structures with transition jumps** (*Vol. II, Ch. 1*): collapse a two-regime CIR yield curve with jump-on-transition into a 3-equation coupled affine ODE ($\dot{b}, \dot{\mathbf{v}}$), recovering the full 1–10Y curve to $< 10^{-6}\,\mathrm{bps}$ in ~4 ms versus ~0.9 bps in ~400 ms by Monte Carlo.
- **Damping-free transform pricing of vanilla European calls** (*Vol. II, Ch. 2*): compute $E[(S_T - K)_+]$ across 100 strikes on a fixed contour ($R = 1/2$) via $I_{\Delta u}^c$ with exact aliasing subtraction — avoiding moment-explosion failures of $\alpha$-damped FFTs while matching or outperforming tuned Fang–Oosterlee COS on heavy tails (on light tails, COS remains equally fast).
- **Analytic Laplace inversion for first-passage and ruin probabilities** (*Vol. II, Ch. 3*): invert resolvent transforms $\widehat{p}(q)$ along the Fixed Talbot contour $\mathcal{C}_{\mathrm{T}}$, reaching $10^{-14}$ in ~0.03 ms where Gaver–Stehfest stalls around $10^{-7}$ in `float64` and discrete-step Monte Carlo carries monitoring bias.
- **Low-variance Monte Carlo sensitivities of threshold probabilities** (*Vol. II, Ch. 6*): differentiate a discontinuous event $\partial_{S_0} P(S_T > K)$ (exceedance, default, or digital probability) using a smooth Malliavin weight instead of bump-and-revalue finite differences, cutting RMSE by $> 18\times$ at the same CPU cost (and extending cleanly to path averages where multi-step likelihood-ratio variance explodes).
- **Spectral denoising of high-dimensional covariance matrices** (*Vol. III, Ch. 5*): invert Marčenko–Pastur sampling distortion directly through the empirical Stieltjes resolvent (Ledoit–Péché RIE), flattening the noisy eigenvalue bulk back onto the population spectrum and cutting Frobenius error by ~50% on a $120\times 120$ matrix ($n = 240$), well ahead of linear Ledoit–Wolf shrinkage.

<p align="center">
  <picture><img src="docs/benchmarks/trilogy_techniques.png" width="900" alt="Six concrete techniques built from the framework vs. classical and SOTA methods"></picture>
</p>

All curves are reproducible via [`benchmarks/trilogy_techniques.py`](benchmarks/trilogy_techniques.py).

## [Volume I](PDFs/Volume%20I%20-%20Foundations.pdf)

**Foundations: Sewing, Increments, Regularity, and Memory**

Hilbert-space stochastic sewing ($A_{s,t}$), the increment functional $\Lambda$ and Lévy–Khintchine representation, unified Itô/Stratonovich/Marcus calculus, multiplicative sewing and weighted operators $\mathcal{L}^M$, nonlinear SDEs and weighted Feynman–Kac, singular integrands and local times, Volterra sewing for fractional processes, and path signatures in the tensor algebra.

<p align="center">
  <picture><img src="docs/covers/volume-1.png" width="820" alt="Volume I: front and back cover"></picture>
</p>

[Read the PDF](PDFs/Volume%20I%20-%20Foundations.pdf) · 114 pages

## [Volume II](PDFs/Volume%20II%20-%20Operators%2C%20Duality%2C%20and%20Nonlinear%20Analysis.pdf)

**Operators, Duality, and Nonlinear Analysis**

Operator duality and affine regime-switching systems, universal Mellin–Fourier transforms and exact trapezoidal aliasing brackets, resolvents and analytic Laplace inversion, Wiener–Hopf factorization for two-sided jumps, Sturm–Liouville spectral expansions, Malliavin integration by parts, large deviations and short-time geodesics, stochastic control (HJB, viscosity, impulse QVI), backward SDEs and $g$-expectations, McKean–Vlasov dynamics, Gyöngy projection, and Martingale Optimal Transport.

<p align="center">
  <picture><img src="docs/covers/volume-2.png" width="820" alt="Volume II: front and back cover"></picture>
</p>

[Read the PDF](PDFs/Volume%20II%20-%20Operators%2C%20Duality%2C%20and%20Nonlinear%20Analysis.pdf) · 100 pages

## [Volume III](PDFs/Volume%20III%20-%20Noncommutative%20Calculus%20and%20Random%20Matrices.pdf)

**Noncommutative Calculus and Random Matrices**

Multilinear increment functionals $\Lambda^n$ unifying $N = 1$, finite $N$, and $N = \infty$, quantitative $O(N^{-1/2})$ convergence to Voiculescu's free Burgers limit and the BBP phase transition, the Voiculescu–Stieltjes dual resolvent integral, Belinschi–Bercovici analytic subordination, and optimal spectral covariance cleaning (Ledoit–Péché RIE).

<p align="center">
  <picture><img src="docs/covers/volume-3.png" width="820" alt="Volume III: front and back cover"></picture>
</p>

[Read the PDF](PDFs/Volume%20III%20-%20Noncommutative%20Calculus%20and%20Random%20Matrices.pdf) · 68 pages
