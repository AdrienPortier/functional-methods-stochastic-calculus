# Functional Methods in Stochastic Calculus

**Adrien Portier**

> [!NOTE]
> These volumes present, in one notation, results of stochastic calculus that are for the most part known. They are shared as an open set of working notes. Feedback, critiques, and corrections are welcome.

Two tools carry most of the exposition: the increment functional $\Lambda_s[g]$, built by stochastic sewing from two-parameter germs $A_{s,t}$, and the resolvent of the weighted generator $\mathcal{L}^M$. The volumes include a dictionary to classical Itô, Lévy, Markov, and free-probability notations. Each chapter pairs conceptual exposition with worked examples, guided exercises, hints, and solutions.

| Volume | Title (PDF) | Chapters | Pages |
| :---: | :--- | :---: | ---: |
| [I](PDFs/Volume%20I%20-%20Foundations.pdf) | [Foundations](PDFs/Volume%20I%20-%20Foundations.pdf) | 8 | 118 |
| [II](PDFs/Volume%20II%20-%20Operators%2C%20Duality%2C%20and%20Nonlinear%20Analysis.pdf) | [Operators, Duality, and Nonlinear Analysis](PDFs/Volume%20II%20-%20Operators%2C%20Duality%2C%20and%20Nonlinear%20Analysis.pdf) | 10 | 108 |
| [III](PDFs/Volume%20III%20-%20Noncommutative%20Calculus%20and%20Random%20Matrices.pdf) | [Noncommutative Calculus and Random Matrices](PDFs/Volume%20III%20-%20Noncommutative%20Calculus%20and%20Random%20Matrices.pdf) | 5 | 70 |

## What Is Known and What Is Specific to the Volumes

| Volume | Main known sources | Specific to the presentation |
| :---: | :--- | :--- |
| I | Lê (stochastic sewing), Émery and Černý–Ruf (integrals of increment functions), Harang–Tindel (Volterra sewing), Chen and Fawcett (signatures) | One construction by sewing, with explicit $L^2$ rates |
| II | Affine and polynomial processes, Fourier pricing, Wiener–Hopf methods, Malliavin calculus, control, BSDEs, McKean–Vlasov equations | Closed-form subtraction and two-sided bracket for the aliasing error; $\Lambda$ used as common notation |
| III | Biane–Speicher and Voiculescu (free stochastic calculus and convolution), Belinschi–Bercovici (subordination), Ledoit–Péché (shrinkage) | An explicit $O(N^{-1/2})$ bound for moments; explicit antiderivatives for tails and truncated expectations |

The last column makes no claim of priority: no systematic search of earlier work was made for these points. The overview of each volume gives a table by chapter with full references.

## [Volume I](PDFs/Volume%20I%20-%20Foundations.pdf)

**Foundations: Sewing, Increments, Regularity, and Memory**

Hilbert-space stochastic sewing ($A_{s,t}$), the increment functional $\Lambda$ and Lévy–Khintchine representation, unified Itô/Stratonovich/Marcus calculus, multiplicative sewing and the weighted generator $\mathcal{L}^M$, nonlinear SDEs and weighted Feynman–Kac, singular integrands and local times, Volterra sewing for fractional processes, and path signatures in the tensor algebra.

<p align="center">
  <picture><img src="docs/covers/volume-1.png" width="820" alt="Volume I: front and back cover"></picture>
</p>

[Read the PDF](PDFs/Volume%20I%20-%20Foundations.pdf) · 118 pages

## [Volume II](PDFs/Volume%20II%20-%20Operators%2C%20Duality%2C%20and%20Nonlinear%20Analysis.pdf)

**Operators, Duality, and Nonlinear Analysis**

Operator duality and affine regime-switching systems, Mellin–Fourier transforms and two-sided bounds on the trapezoidal aliasing error, resolvents and analytic Laplace inversion, Wiener–Hopf factorization for two-sided jumps, Sturm–Liouville spectral expansions, Malliavin integration by parts, large deviations and short-time geodesics, stochastic control (HJB, viscosity, impulse QVI), backward SDEs and $g$-expectations, McKean–Vlasov dynamics, Gyöngy projection, and Martingale Optimal Transport.

<p align="center">
  <picture><img src="docs/covers/volume-2.png" width="820" alt="Volume II: front and back cover"></picture>
</p>

[Read the PDF](PDFs/Volume%20II%20-%20Operators%2C%20Duality%2C%20and%20Nonlinear%20Analysis.pdf) · 108 pages

## [Volume III](PDFs/Volume%20III%20-%20Noncommutative%20Calculus%20and%20Random%20Matrices.pdf)

**Noncommutative Calculus and Random Matrices**

Multilinear increment functionals $\Lambda^n$ unifying $N = 1$, finite $N$, and $N = \infty$, quantitative $O(N^{-1/2})$ convergence to Voiculescu's free Burgers limit and the BBP phase transition, the Voiculescu–Stieltjes dual resolvent integral, Belinschi–Bercovici analytic subordination, and nonlinear shrinkage of covariance eigenvalues (Ledoit–Péché).

<p align="center">
  <picture><img src="docs/covers/volume-3.png" width="820" alt="Volume III: front and back cover"></picture>
</p>

[Read the PDF](PDFs/Volume%20III%20-%20Noncommutative%20Calculus%20and%20Random%20Matrices.pdf) · 70 pages

## Numerical Comparisons

Six problems from the volumes, solved with the method of the text (navy curve) and with published algorithms or direct simulation.

<p align="center">
  <picture><img src="docs/techniques.png" width="900" alt="Six numerical comparisons, with mean and median covariance eigenvalue errors under Gaussian, uniform, and Student-t observations in panel F"></picture>
</p>

[Methods, reference algorithms, and limits of each comparison](docs/comparisons.md)
