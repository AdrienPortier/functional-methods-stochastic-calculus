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

- **Moments of path time-averages** (*Vol. I, Ch. 4–5*). A $5\times 5$ matrix exponential gives the fourth moment of $A_T = \frac{1}{T}\int_0^T S_t\,\mathrm{d}t$. The benchmark measures relative error against a 65-digit reference as the GBM drift decreases to $10^{-14}$, including the loss of precision in the `float64` divided difference.
- **Regime-switching term structures with transition jumps** (*Vol. II, Ch. 1*). A coupled affine ODE and a 200-step Monte Carlo scheme compute the same yields at maturities 1, 2, 5 and 10 years. Errors are measured against a high-accuracy adaptive ODE solve. At the smallest errors, the comparison includes the numerical uncertainty of that reference.
- **Transform pricing of European calls** (*Vol. II, Ch. 2*). The corrected Mellin trapezoid on $R=1/2$, Fang–Oosterlee COS and the Carr–Madan FFT all price the same 100 strikes in Kou's jump-diffusion model. The reference uses adaptive integration on a separate contour. Carr–Madan uses admissible damping $\alpha=0.60$ and the sweep includes $N=16\,384$.
- **Laplace inversion for first-passage probabilities** (*Vol. II, Ch. 3*). Fixed Talbot and Gaver–Stehfest are compared with the analytic Brownian hitting probability at every even order from 4 through 44 and 32, respectively. The curves show both minima and subsequent `float64` deterioration. The script also reports an equal-budget timing comparison with precomputed nodes and weights.
- **Monte Carlo sensitivity of a threshold probability** (*Vol. II, Ch. 6*). A Malliavin weight and a forward finite difference with common random numbers estimate $\partial_{S_0} P(S_T>K)$. Each point reports RMSE over 60 replications against an analytic derivative.
- **Spectral denoising of high-dimensional covariance matrices** (*Vol. III, Ch. 5*). In one Gaussian sample of size 200, the $120\times 120$ population covariance has 105 eigenvalues at 1 and 15 at 4.5. The panel shows signed errors for all 120 sorted eigenvalues, then Frobenius errors for the full matrices. These are 12.47 for the sample covariance, 8.61 for Ledoit–Wolf fitted from the data, and 7.78 for the finite-sample resolvent RIE with isotonic pooling.

<p align="center">
  <picture><img src="docs/benchmarks/trilogy_techniques.png" width="900" alt="Six numerical comparisons, with shared time budgets for yields, calls and sensitivities, and covariance errors by rank and in Frobenius norm"></picture>
</p>

Panels (b), (c) and (e) use logarithmic time axes. Within each panel, the dotted vertical line marks the same measured time budget for all methods. The script extends each initial sweep until it reaches or crosses that budget. Every measured point remains visible, including points beyond the budget. Rings mark the lowest measured error each method achieved within the budget. Timings use one BLAS thread and vary by machine.

Run the [benchmark script](benchmarks/trilogy_techniques.py) from the repository root to regenerate the figure.

```sh
python -m pip install numpy scipy matplotlib scikit-learn threadpoolctl
python benchmarks/trilogy_techniques.py
```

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
