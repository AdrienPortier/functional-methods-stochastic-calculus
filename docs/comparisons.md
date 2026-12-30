# Numerical Comparisons

The navy curve in each panel implements the method developed or derived in the named volume. **Reference** identifies a published algorithm used for comparison, and **Baseline** identifies a direct classical calculation or simulation. The table gives the exact implementation and the relevant prior work for each comparison.

| Problem | Implementation in the volumes | Published reference methods and classical baselines |
| :--- | :--- | :--- |
| **(a) Fourth moment of a GBM time average** | **Vol. I, Ch. 4–5.** Solve the five-state moment system with a 5 × 5 matrix exponential. | Closed-form divided differences in `float64` and 150,000-path Monte Carlo. The error uses a 65-digit divided-difference reference, with drifts down to 10<sup>−14</sup>. |
| **(b) Regime-switching CIR yields with transition jumps** | **Vol. II, Ch. 1.** Evolve the coupled affine transform by RK4 and recover yields at 1, 2, 5 and 10 years. | A 200-step Euler Monte Carlo baseline computes the same yields. An adaptive DOP853 solve sets the numerical reference, whose uncertainty matters near the smallest discrepancies. |
| **(c) European call prices under Kou's model** | **Vol. II, Ch. 2.** Price via the capped payoff's Mellin transform on <i>R</i> = 1/2 and subtract the closed-form leading trapezoidal aliasing term. | COS via put–call parity and Carr–Madan's damped FFT with <i>α</i> = 0.60, including <i>N</i> = 16,384. All methods price the same 100 strikes against independent adaptive quadrature. [Fang–Oosterlee (2008)](https://doi.org/10.1137/080718061), [Carr–Madan (1999)](https://doi.org/10.21314/JCF.1999.043). |
| **(d) Brownian first-passage probability** | **Vol. II, Ch. 3.** Derive the Laplace transform from the resolvent and invert it with Fixed Talbot. Sweep every even order through 44. [Abate–Valkó (2004)](https://doi.org/10.1002/nme.995). | Gaver–Stehfest through order 32 and 80,000-path Monte Carlo with discrete monitoring. Errors use the analytic hitting probability. [Stehfest (1970)](https://doi.org/10.1145/361953.361969). |
| **(e) Sensitivity of an exceedance probability** | **Vol. II, Ch. 6.** Evaluate a Malliavin-weighted indicator for the derivative of P(<i>S<sub>T</sub></i> &gt; <i>K</i>) with respect to <i>S</i><sub>0</sub>. [Fournié et al. (1999)](https://doi.org/10.1007/s007800050068). | Forward finite differences with paired paths and a step of 0.05. Both estimators are assessed against the analytic derivative using RMSE across 60 trials. The gain of the weighted estimator depends on the step: about 23 to 25 times with 0.05, but only 4 to 8 times with a well-chosen step. |
| **(f) Covariance eigenvalue errors by rank** | **Vol. III, Ch. 5.** Apply the empirical resolvent and isotonic pooling to samples with 120 variables and 240 observations. [Ledoit–Péché (2011)](https://doi.org/10.1007/s00440-010-0298-3). | Sample covariance and oracle linear shrinkage, whose coefficient uses the true covariance. The curves show mean and median absolute eigenvalue errors over 10,000 samples per distribution. |

<p align="center">
  <picture><img src="techniques.png" width="900" alt="Six numerical comparisons, with mean and median covariance eigenvalue errors under Gaussian, uniform, and Student-t observations in panel F"></picture>
</p>

Panels (b), (c) and (e) use logarithmic time axes. The dotted vertical line marks the same measured time budget for all methods in a panel. Points beyond the budget show the rest of the sweep. Rings mark the lowest measured error each method achieved within the budget. Timings use one BLAS thread and vary by machine.

Panel (f) uses independent, centered coordinates of unit variance under Gaussian, uniform and Student-t distributions with 3 degrees of freedom. All three use the original 120-dimensional population covariance. For ranks 1–117, whose population eigenvalue is 1, the curves show the sample mean and median of $|\widehat\lambda_i-1|$.

This error measures the distance to the population eigenvalues. The Ledoit–Péché formula targets another quantity, $u_i^\top \Sigma u_i$, where $u_i$ is the sample eigenvector. Panel (f) is therefore not a test of its optimality.
