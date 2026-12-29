# Functional Methods in Stochastic Calculus

**Adrien Portier**

> [!NOTE]
> This repository is an exploratory attempt at a unified functional formalization of stochastic calculus and related analytical tools, shared as an open set of working notes. Feedback, critiques, and corrections are welcome.

Three interconnected volumes of working notes built around three analytical primitives — stochastic sewing germs $A_{s,t}$, the infinitesimal increment functional $\Lambda_s[g]$, and the weighted generator $\mathcal{L}^M$ — with an explicit dictionary to classical Itô, Lévy, Markov, and free-probability notations. Each chapter pairs conceptual exposition with worked examples, guided exercises, hints, and solutions.

| Volume | Title (PDF) | Chapters | Pages |
| :---: | :--- | :---: | ---: |
| [I](PDFs/Volume%20I%20-%20Foundations.pdf) | [Foundations](PDFs/Volume%20I%20-%20Foundations.pdf) | 8 | 114 |
| [II](PDFs/Volume%20II%20-%20Operators%2C%20Duality%2C%20and%20Nonlinear%20Analysis.pdf) | [Operators, Duality, and Nonlinear Analysis](PDFs/Volume%20II%20-%20Operators%2C%20Duality%2C%20and%20Nonlinear%20Analysis.pdf) | 10 | 100 |
| [III](PDFs/Volume%20III%20-%20Noncommutative%20Calculus%20and%20Random%20Matrices.pdf) | [Noncommutative Calculus and Random Matrices](PDFs/Volume%20III%20-%20Noncommutative%20Calculus%20and%20Random%20Matrices.pdf) | 5 | 68 |

## [Volume I](PDFs/Volume%20I%20-%20Foundations.pdf)

**Foundations: Sewing, Increments, Regularity, and Memory**

Hilbert-space stochastic sewing ($A_{s,t}$), the increment functional $\Lambda$ and Lévy–Khintchine representation, unified Itô/Stratonovich/Marcus calculus, multiplicative sewing and the weighted generator $\mathcal{L}^M$, nonlinear SDEs and weighted Feynman–Kac, singular integrands and local times, Volterra sewing for fractional processes, and path signatures in the tensor algebra.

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

## What You Can Build with This Framework

The navy curve in each panel implements the method developed or derived in the named volume. **Reference** identifies a published algorithm used for comparison, and **Baseline** identifies a direct classical calculation or simulation. The table gives the exact implementation and the relevant prior work for each comparison.

| Problem | Implementation in the volumes | Published reference methods and classical baselines |
| :--- | :--- | :--- |
| **(a) Fourth moment of a GBM time average** | **Vol. I, Ch. 4–5.** Solve the five-state moment system with a 5 × 5 matrix exponential. | Closed-form divided differences in `float64` and 150,000-path Monte Carlo. The error uses a 65-digit divided-difference reference, with drifts down to 10<sup>−14</sup>. |
| **(b) Regime-switching CIR yields with transition jumps** | **Vol. II, Ch. 1.** Evolve the coupled affine transform by RK4 and recover yields at 1, 2, 5 and 10 years. | A 200-step Euler Monte Carlo baseline computes the same yields. An adaptive DOP853 solve sets the numerical reference, whose uncertainty matters near the smallest discrepancies. |
| **(c) European call prices under Kou's model** | **Vol. II, Ch. 2.** Price via the capped payoff's Mellin transform on <i>R</i> = 1/2 and subtract the closed-form leading trapezoidal aliasing term. | COS via put–call parity and Carr–Madan's damped FFT with <i>α</i> = 0.60, including <i>N</i> = 16,384. All methods price the same 100 strikes against independent adaptive quadrature. [Fang–Oosterlee (2008)](https://doi.org/10.1137/080718061), [Carr–Madan (1999)](https://doi.org/10.21314/JCF.1999.043). |
| **(d) Brownian first-passage probability** | **Vol. II, Ch. 3.** Derive the Laplace transform from the resolvent and invert it with Fixed Talbot. Sweep every even order through 44. [Abate–Valkó (2004)](https://doi.org/10.1002/nme.995). | Gaver–Stehfest through order 32 and 80,000-path Monte Carlo with discrete monitoring. Errors use the analytic hitting probability. [Stehfest (1970)](https://doi.org/10.1145/361953.361969). |
| **(e) Sensitivity of an exceedance probability** | **Vol. II, Ch. 6.** Evaluate a Malliavin-weighted indicator for the derivative of P(<i>S<sub>T</sub></i> &gt; <i>K</i>) with respect to <i>S</i><sub>0</sub>. [Fournié et al. (1999)](https://doi.org/10.1007/s007800050068). | Forward finite differences with paired paths and a step of 0.05. Both estimators are assessed against the analytic derivative using RMSE across 60 trials. |
| **(f) Covariance eigenvalue errors by rank** | **Vol. III, Ch. 5.** Apply the empirical resolvent and isotonic pooling to samples with 120 variables and 240 observations. [Ledoit–Péché (2011)](https://doi.org/10.1007/s00440-010-0298-3). | Sample covariance and oracle linear shrinkage, whose coefficient uses the true covariance. The curves show mean and median absolute eigenvalue errors over 10,000 samples per distribution. |

<p align="center">
  <picture><img src="docs/techniques.png" width="900" alt="Six numerical comparisons, with mean and median covariance eigenvalue errors under Gaussian, uniform, and Student-t observations in panel F"></picture>
</p>

Panels (b), (c) and (e) use logarithmic time axes. The dotted vertical line marks the same measured time budget for all methods in a panel. Points beyond the budget show the rest of the sweep. Rings mark the lowest measured error each method achieved within the budget. Timings use one BLAS thread and vary by machine.

Panel (f) uses independent, centered coordinates of unit variance under Gaussian, uniform and Student-t distributions with 3 degrees of freedom. All three use the original 120-dimensional population covariance. For ranks 1–117, whose population eigenvalue is 1, the curves show the sample mean and median of $|\widehat\lambda_i-1|$.
