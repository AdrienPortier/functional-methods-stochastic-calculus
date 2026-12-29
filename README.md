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

The navy curve in each panel implements the method developed or derived in the named volume. **Reference** identifies a published algorithm used for comparison, and **Baseline** identifies a direct classical calculation or simulation. The table gives the exact implementation and the relevant prior work for each comparison.

| Problem | Implementation in the volumes | Published reference methods and classical baselines |
| :--- | :--- | :--- |
| **(a) Fourth moment of a GBM time average** | **Vol. I, Ch. 4–5.** Solve the five-state moment system with a $5\times5$ matrix exponential. | Closed-form divided differences in `float64` and 150,000-path Monte Carlo. The error uses a 65-digit divided-difference reference, with drifts down to $10^{-14}$. |
| **(b) Regime-switching CIR yields with transition jumps** | **Vol. II, Ch. 1.** Evolve the coupled affine transform by RK4 and recover yields at 1, 2, 5 and 10 years. | A 200-step Euler Monte Carlo baseline computes the same yields. An adaptive DOP853 solve sets the numerical reference, whose uncertainty matters near the smallest discrepancies. |
| **(c) European call prices under Kou's model** | **Vol. II, Ch. 2.** Price via the capped payoff's Mellin transform on $R=1/2$ and subtract the closed-form leading trapezoidal aliasing term. | COS via put–call parity and Carr–Madan's damped FFT with $\alpha=0.60$, including $N=16\,384$. All methods price the same 100 strikes against independent adaptive quadrature. [Fang–Oosterlee (2008)](https://doi.org/10.1137/080718061), [Carr–Madan (1999)](https://doi.org/10.21314/JCF.1999.043). |
| **(d) Brownian first-passage probability** | **Vol. II, Ch. 3.** Derive the Laplace transform from the resolvent and invert it with Fixed Talbot. Sweep every even order through 44. [Abate–Valkó (2004)](https://doi.org/10.1002/nme.995). | Gaver–Stehfest through order 32 and 80,000-path Monte Carlo with discrete monitoring. Errors use the analytic hitting probability. The script also compares inversion time with nodes and weights precomputed. [Stehfest (1970)](https://doi.org/10.1145/361953.361969). |
| **(e) Sensitivity of an exceedance probability** | **Vol. II, Ch. 6.** Evaluate a Malliavin-weighted indicator for $\partial_{S_0}P(S_T>K)$. [Fournié et al. (1999)](https://doi.org/10.1007/s007800050068). | Forward finite differences with paired paths and a step of 0.05. Both estimators are assessed against the analytic derivative using RMSE across 60 trials. |

<p align="center">
  <picture><img src="docs/benchmarks/trilogy_techniques.png" width="900" alt="Five numerical comparisons for Volumes I and II, with shared time budgets for yields, calls and sensitivities"></picture>
</p>

Panels (b), (c) and (e) use logarithmic time axes. Within each panel, the dotted vertical line marks the same measured time budget for all methods. The script extends each initial sweep until it reaches or crosses that budget. Every measured point remains visible, including points beyond the budget. Rings mark the lowest measured error each method achieved within the budget. Timings use one BLAS thread and vary by machine.

Run the [benchmark script](benchmarks/trilogy_techniques.py) from the repository root to regenerate panels (a)–(e).

```sh
python -m pip install numpy scipy matplotlib threadpoolctl
python benchmarks/trilogy_techniques.py
```

### Covariance eigenvalues (Vol. III, Ch. 5)

<p align="center">
  <picture><img src="docs/benchmarks/covariance_spectrum_original.png" width="760" alt="Original panel comparing sorted covariance eigenvalues for a synthetic example with 120 variables and 240 observations"></picture>
</p>

The original illustration uses one synthetic sample of 240 observations in dimension 120. The population has 117 unit eigenvalues and three elevated eigenvalues at 3.5, 5.5 and 8.5. The navy curve applies the Ledoit–Péché resolvent formula with isotonic pooling. The green curve labeled “Ledoit–Wolf” uses a linear shrinkage coefficient fitted with the true population covariance, so its score is an oracle comparison. The displayed Frobenius errors are 8.7 for the sample covariance, 6.1 for oracle linear shrinkage and 4.4 for the resolvent estimate. [Original figure generator](https://github.com/AdrienPortier/functional-methods-stochastic-calculus/blob/32c3a9e70db1212d54bec936d999671b041e819d/benchmarks/trilogy_techniques.py#L427-L454) · [Ledoit–Péché (2011)](https://doi.org/10.1007/s00440-010-0298-3)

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
