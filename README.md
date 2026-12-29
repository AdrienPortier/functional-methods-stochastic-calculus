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
| **(f) Covariance estimation on measured data** | **Vol. III, Ch. 5.** Apply the Ledoit–Péché formula with the empirical Stieltjes resolvent at $\lambda_i+\mathrm{i}/\sqrt{n-1}$ after rescaling the sample to unit mean variance, then apply isotonic regression to the weights and restore the scale. [Ledoit–Péché (2011)](https://doi.org/10.1007/s00440-010-0298-3). | Sample covariance, data-fitted linear shrinkage and analytical nonlinear shrinkage with an Epanechnikov kernel. The four estimators use the same subsamples from each measured dataset. [Ledoit–Wolf's linear estimator (2004)](https://doi.org/10.1016/S0047-259X(03)00096-4), [Ledoit–Wolf's nonlinear estimator (2020)](https://doi.org/10.1214/19-AOS1921). |

<p align="center">
  <picture><img src="docs/benchmarks/trilogy_techniques.png" width="900" alt="Six numerical comparisons with shared time budgets and covariance estimation errors across four measured datasets, two sample sizes and two unit conventions"></picture>
</p>

Panels (b), (c) and (e) use logarithmic time axes. Within each panel, the dotted vertical line marks the same measured time budget for all methods. The script extends each initial sweep until it reaches or crosses that budget. Every measured point remains visible, including points beyond the budget. Rings mark the lowest measured error each method achieved within the budget. Timings use one BLAS thread and vary by machine.

Panel (f) uses four public measurement datasets. For each dataset and ratio $p/(n-1)\approx 0.35$ or $0.65$, all four methods receive the same 200 random subsets of rows drawn without replacement. Each method estimates the mean from its own subsample. The target is the covariance of the full observed dataset using divisor $N-1$. The same row draws are scored in original units and after each feature is divided by its full-dataset standard deviation. The second convention makes the empirical correlation matrix the target. The experiment treats the observed rows as a finite population and evaluates contemporaneous covariance.

| Dataset | Rows | Features kept | Source |
| :--- | ---: | ---: | :--- |
| Building energy | 19,735 | 25 | [Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G) |
| Cell imaging | 569 | 30 | [Diagnostic Wisconsin Breast Cancer](https://doi.org/10.24432/C5DW2B) |
| Gas sensing | 13,910 | 128 | [Gas Sensor Array Drift](https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset) |
| Materials | 21,263 | 81 | [Superconductivity Data](https://www.archive.ics.uci.edu/dataset/464/superconductivty%2Bdata) |

For each estimator, the graph shows the relative Frobenius error $\|\widehat\Sigma-\Sigma\|_F/\|\Sigma\|_F$ for all 3,200 combinations of subsample and unit convention. Solid dots mark medians and horizontal segments span the 10th to 90th percentiles. The [eigenvalue figure](docs/benchmarks/covariance_spectra.png) shows rank-by-rank errors for the four datasets with standardized variables and $p/(n-1)\approx0.65$.

The resolvent implementation has the highest median error in all 16 dataset, ratio and scale combinations. With standardized inputs its median relative error ranges from 51.9% to 92.0%. The rank plots show substantial underestimation of the largest eigenvalues. In the normalized sample spectrum, write $m=n-1$ and $z_i=\lambda_i+\mathrm{i}/\sqrt{m}$. The term $j=i$ in the empirical resolvent contributes $\lambda_i/\sqrt{m}$ to the magnitude of the imaginary part of $1-c-cz_i\widehat m(z_i)$. The other terms have the same sign because $\mathrm{Im}[z_i/(\lambda_j-z_i)]\ge0$. This gives the bound $\xi_i/\lambda_i\le m/\lambda_i^2$ before isotonic pooling and explains the strong attenuation when the normalized spectrum has large leading eigenvalues.

Run the [benchmark script](benchmarks/trilogy_techniques.py) from the repository root to regenerate both figures. On first run it downloads the three UCI archives in the system's temporary directory and verifies their checksums. The cell imaging data ships with scikit-learn.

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
