"""Generate the six numerical comparisons in docs/benchmarks/trilogy_techniques.png."""
from decimal import Decimal, localcontext
from fractions import Fraction
import math
import time
from pathlib import Path
import numpy as np
from scipy.integrate import quad_vec, solve_ivp
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.stats import norm
from sklearn.covariance import ledoit_wolf
from threadpoolctl import threadpool_limits
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

from covariance_data import load_measurements

mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.3,
    "axes.titlesize": 9.7,
    "axes.labelsize": 8.9,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "legend.fontsize": 7.3,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.65,
})

NAVY = "#142740"
TEAL = "#137A63"
RUST = "#C44E18"
PURPLE = "#6A3D9A"
BLACK = "#1A1A1A"

ROOT = Path(__file__).resolve().parent.parent
OUT_PNG = ROOT / "docs" / "benchmarks" / "trilogy_techniques.png"
SPECTRUM_PNG = OUT_PNG.with_name("covariance_spectra.png")


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.55, color="#888888")


def time_call(run):
    start = time.perf_counter()
    result = run()
    first_ms = (time.perf_counter() - start) * 1000
    repeats = min(300, int(40 / first_ms))
    if repeats < 2:
        return first_ms, result
    start = time.perf_counter()
    for _ in range(repeats):
        result = run()
    return (time.perf_counter() - start) * 1000 / repeats, result


def common_budget_sweeps(*sweeps):
    """Keep every base point and extend each sweep through the same CPU budget."""
    series = [[(config, *measure(config)) for config in configs]
              for configs, measure, _ in sweeps]
    budget = max(ms for points in series for _, ms, _ in points)
    for points, (_, measure, grow) in zip(series, sweeps):
        while max(ms for _, ms, _ in points) < budget:
            config = grow(points[-1][0])
            points.append((config, *measure(config)))
    return budget, series


def best_at_budget(points, budget):
    return min((point for point in points if point[1] <= budget), key=lambda point: point[2])


def relative_decimal_error(value, reference):
    return float(abs(Decimal.from_float(float(value)) - reference) / reference)


def time_average_reference(r, sig, T):
    # Evaluate the divided difference independently of expm, with enough
    # precision to resolve the close nodes at the smallest drift.
    with localcontext() as ctx:
        ctx.prec = 65
        r, sig, T = (Decimal(str(x)) for x in (r, sig, T))
        nodes = [j * r + j * (j - 1) * sig * sig / 2 for j in range(5)]
        return 24 / T**4 * sum(
            (T * node).exp() / math.prod(node - x for i, x in enumerate(nodes) if i != j)
            for j, node in enumerate(nodes)
        )


# =========================================================================
# (a) Vol. I, Ch. 4-5: Exact 4th moment E[A_T^4] as r -> 1e-14 (full range)
# =========================================================================
def bench_panel_a():
    sig, T = 0.20, 1.0
    rs = np.logspace(-1, -14, 14)
    expm_err, dd_err, mc_err = [], [], []
    rng = np.random.default_rng(123)
    steps = 100
    dt, s_dt = T / steps, math.sqrt(T / steps)
    Z_mc = rng.standard_normal((150000, steps))

    L0 = np.zeros((5, 5))
    for k in range(5):
        j = 4 - k
        L0[k, k] = 0.5 * j * (j - 1) * sig * sig
        if k >= 1:
            L0[k, k - 1] = k
    p0 = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    expm_ms, _ = time_call(lambda: (expm(T * L0) @ p0)[4])

    for r in rs:
        kap = [j * r + 0.5 * j * (j - 1) * sig * sig for j in range(5)]
        L = np.zeros((5, 5))
        for k in range(5):
            j = 4 - k
            L[k, k] = kap[j]
            if k >= 1:
                L[k, k - 1] = k
        exact_m4 = time_average_reference(r, sig, T)
        val_expm = (expm(T * L) @ p0)[4] / T**4
        expm_err.append(relative_decimal_error(val_expm, exact_m4))

        dd_val = 0.0
        for j in range(5):
            prod = 1.0
            for i in range(5):
                if i != j:
                    prod *= (kap[j] - kap[i])
            dd_val += math.exp(T * kap[j]) / prod
        dd_val *= 24.0 / T**4
        dd_err.append(relative_decimal_error(dd_val, exact_m4))

        S = np.exp(np.cumsum((r - 0.5 * sig * sig) * dt + sig * s_dt * Z_mc, axis=1))
        A = (0.5 + np.sum(S[:, :-1], axis=1) + 0.5 * S[:, -1]) * (dt / T)
        mc_err.append(relative_decimal_error(np.mean(A**4), exact_m4))

    return rs, expm_err, dd_err, mc_err, expm_ms


# =========================================================================
# (b) Vol. II, Ch. 1: 2-Regime CIR Yield Curve + Transition Jumps (full range)
# =========================================================================
MATURITIES = (1, 2, 5, 10)
CIR_A, CIR_R1, CIR_R2, CIR_XI = 0.35, 0.02, 0.05, 0.08
CIR_Q12, CIR_Q21, CIR_ETA = 0.15, 0.40, 50.0
CIR_R0 = 0.025


def cir_rhs(b, v):
    db = 0.5 * CIR_XI**2 * b**2 - CIR_A * b - 1.0
    jump_transform = CIR_ETA / (CIR_ETA - b)
    A = np.array([[CIR_A * CIR_R1 * b - CIR_Q12, CIR_Q12 * jump_transform],
                  [CIR_Q21, CIR_A * CIR_R2 * b - CIR_Q21]])
    return db, A @ v


def cir_yield(T, b, v1):
    return -(CIR_R0 * b + math.log(v1)) / T


def solve_2reg_rk4(n_steps):
    Tmax = MATURITIES[-1]
    if n_steps < Tmax or n_steps % Tmax:
        raise ValueError("RK4 step count must be a positive multiple of ten")
    h = Tmax / n_steps
    b = 0.0
    v = np.array([1.0, 1.0])
    target_steps = {T * n_steps // Tmax: T for T in MATURITIES}
    out = {}
    for k in range(1, n_steps + 1):
        k1b, k1v = cir_rhs(b, v)
        k2b, k2v = cir_rhs(b + 0.5 * h * k1b, v + 0.5 * h * k1v)
        k3b, k3v = cir_rhs(b + 0.5 * h * k2b, v + 0.5 * h * k2v)
        k4b, k4v = cir_rhs(b + h * k3b, v + h * k3v)
        b += (h / 6.0) * (k1b + 2 * k2b + 2 * k3b + k4b)
        v += (h / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        if k in target_steps:
            T = target_steps[k]
            out[T] = cir_yield(T, b, v[0])
    return out


def cir_monte_carlo(n_paths):
    rng = np.random.default_rng(7)
    steps, dt = 200, 10.0 / 200
    s_dt = math.sqrt(dt)
    r = np.full(n_paths, CIR_R0)
    reg = np.zeros(n_paths, dtype=np.int8)
    int_r = np.zeros(n_paths)
    target_steps = {round(T / dt): T for T in MATURITIES}
    yields = {}
    for k in range(1, steps + 1):
        rp = np.maximum(r, 0.0)
        int_r += rp * dt
        rbar = np.where(reg == 0, CIR_R1, CIR_R2)
        r = rp + CIR_A * (rbar - rp) * dt + CIR_XI * np.sqrt(rp) * s_dt * rng.standard_normal(n_paths)
        u = rng.random(n_paths)
        sw12 = (reg == 0) & (u < CIR_Q12 * dt)
        sw21 = (reg == 1) & (u < CIR_Q21 * dt)
        r[sw12] += rng.exponential(1.0 / CIR_ETA, size=int(np.sum(sw12)))
        reg[sw12] = 1
        reg[sw21] = 0
        if k in target_steps:
            T = target_steps[k]
            yields[T] = -math.log(float(np.mean(np.exp(-int_r)))) / T
    return yields


def bench_panel_b():
    def rhs(_, state):
        db, dv = cir_rhs(state[0], state[1:])
        return np.r_[db, dv]

    reference = solve_ivp(rhs, (0, 10), [0, 1, 1], t_eval=MATURITIES,
                          method="DOP853", rtol=2.3e-14, atol=1e-16)
    if not reference.success:
        raise RuntimeError(reference.message)
    y_ref = {T: cir_yield(T, b, v1) for T, (b, v1, _) in zip(MATURITIES, reference.y.T)}

    def measure(run, size):
        ms, yields = time_call(lambda: run(size))
        return ms, max(abs(yields[T] - y_ref[T]) * 1e4 for T in MATURITIES)

    return common_budget_sweeps(
        ([10, 20, 40, 80, 160, 320, 640], lambda n: measure(solve_2reg_rk4, n), lambda n: 2 * n),
        ([100, 400, 1000, 5000, 20000, 80000, 200000], lambda n: measure(cir_monte_carlo, n), lambda n: 2 * n),
    )


# =========================================================================
# (c) Vol. II, Ch. 2: Vanilla European Call (100 strikes, full convergence)
# =========================================================================
def kou_cf_log(u, r=0.03, T=1.0, sig=0.20, lam=1.0, p_up=0.4, eta_p=2.2, eta_m=5.0):
    mgf1 = p_up * eta_p / (eta_p - 1.0) + (1.0 - p_up) * eta_m / (eta_m + 1.0)
    iu = 1j * u
    mgf_iu = p_up * eta_p / (eta_p - iu) + (1.0 - p_up) * eta_m / (eta_m + iu)
    drift = r - 0.5 * sig * sig - lam * (mgf1 - 1.0)
    return np.exp(T * (drift * iu + 0.5 * sig * sig * iu * iu + lam * (mgf_iu - 1.0)))


def kou_mellin_phi(zeta, S0=100.0, r=0.03, T=1.0, sig=0.20, lam=1.0, p_up=0.4, eta_p=2.2, eta_m=5.0):
    mgf1 = p_up * eta_p / (eta_p - 1.0) + (1.0 - p_up) * eta_m / (eta_m + 1.0)
    mgf_z = p_up * eta_p / (eta_p - zeta) + (1.0 - p_up) * eta_m / (eta_m + zeta)
    drift = r - 0.5 * sig * sig - lam * (mgf1 - 1.0)
    return math.exp(-r * T) * (S0 ** zeta) * np.exp(T * (drift * zeta + 0.5 * sig * sig * zeta * zeta + lam * (mgf_z - 1.0)))


def cos_kou_100(Ks, N, S0=100.0, r=0.03, T=1.0, sig=0.20, lam=1.0, p_up=0.4, eta_p=2.2, eta_m=5.0, L=12.0):
    mgf1 = p_up * eta_p / (eta_p - 1.0) + (1.0 - p_up) * eta_m / (eta_m + 1.0)
    drift = r - 0.5 * sig * sig - lam * (mgf1 - 1.0)
    c1 = T * (drift + lam * (p_up / eta_p - (1.0 - p_up) / eta_m))
    c2 = T * (sig * sig + 2.0 * lam * (p_up / (eta_p ** 2) + (1.0 - p_up) / (eta_m ** 2)))
    c4 = T * (24.0 * lam * (p_up / (eta_p ** 4) + (1.0 - p_up) / (eta_m ** 4)))
    width = L * math.sqrt(c2 + math.sqrt(c4))
    a, b = c1 - width, c1 + width
    ba = b - a
    k = np.arange(N, dtype=float)
    u = k * math.pi / ba
    ea = math.exp(a)
    cos_0, sin_0 = np.cos(-u * a), np.sin(-u * a)
    chi = (cos_0 - ea + u * sin_0) / (1.0 + u * u)
    psi = np.empty(N)
    psi[0] = -a
    psi[1:] = sin_0[1:] / u[1:]
    Vk_put = (2.0 / ba) * (psi - chi)
    Vk_put[0] *= 0.5
    cf = kou_cf_log(u, r, T, sig, lam, p_up, eta_p, eta_m)
    phase = np.exp(1j * np.outer(np.log(S0 / Ks) - a, u))
    puts = Ks * math.exp(-r * T) * np.real(phase @ (cf * Vk_put))
    return puts + S0 - Ks * math.exp(-r * T)


def carrmadan_fft_100(Ks, N, alpha=0.60, du=0.25, S0=100.0):
    j = np.arange(N, dtype=float)
    v = j * du
    dk = 2.0 * math.pi / (N * du)
    b = 0.5 * N * dk
    w = np.full(N, du)
    w[0] = 0.5 * du
    z = (alpha + 1.0) + 1j * v
    denom = alpha * alpha + alpha - v * v + 1j * (2.0 * alpha + 1.0) * v
    psi_v = kou_mellin_phi(z) / denom
    k0 = math.log(S0) - b
    fft_out = np.fft.fft(np.exp(-1j * k0 * v) * psi_v * w)
    k_grid = k0 + j * dk
    c_grid = (np.exp(-alpha * k_grid) / math.pi) * np.real(fft_out)
    logK = np.log(Ks)
    lo = max(0, int(np.searchsorted(k_grid, logK[0])) - 6)
    hi = min(N, int(np.searchsorted(k_grid, logK[-1])) + 7)
    return CubicSpline(k_grid[lo:hi], c_grid[lo:hi])(logK)


def trilogy_mellin_100(Ks, n_pos, du, S0=100.0, r=0.03, T=1.0):
    phi0, phi1 = math.exp(-r * T), S0
    ks_p = np.arange(1, n_pos + 1, dtype=float)
    zs_p = 0.5 + 1j * ks_p * du
    w0 = float(np.real(kou_mellin_phi(0.5) / 0.25))
    wp = kou_mellin_phi(zs_p) / (zs_p * (1.0 - zs_p))
    phase = np.exp(-1j * np.outer(np.log(Ks), ks_p * du))
    I_du = np.sqrt(Ks) * (w0 + 2.0 * np.real(phase @ wp)) * (du / (2.0 * math.pi))
    alias_ratio = math.exp(-math.pi / du)
    return phi1 - (I_du - (Ks * phi0 + phi1) * alias_ratio / (1.0 - alias_ratio))


def bench_panel_c():
    Ks = np.linspace(70.0, 140.0, 100)
    S0, alpha = 100.0, 0.8
    log_moneyness = np.log(Ks / S0)
    scale = S0 * np.exp(-0.03 - alpha * log_moneyness) / math.pi

    def integrand(u):
        z = alpha + 1j * u
        return scale * np.real(np.exp(-1j * u * log_moneyness) * kou_cf_log(u - 1j * (1 + alpha))
                               / (z * (z + 1)))

    # Adaptive integration on a separate admissible contour, without FFT interpolation.
    C_ref, _ = quad_vec(integrand, 0, 120, epsabs=1e-12, epsrel=1e-14, norm="max")

    def measure(run):
        ms, prices = time_call(run)
        return ms, float(np.max(np.abs(prices - C_ref)))

    def refine(config):
        size, du = config
        return size * 2, du / math.sqrt(2)

    return common_budget_sweeps(
        ([(12, 0.85), (20, 0.65), (32, 0.52), (48, 0.42), (72, 0.35), (104, 0.29), (140, 0.25), (180, 0.22)],
         lambda config: measure(lambda: trilogy_mellin_100(Ks, *config)), refine),
        ([32, 64, 96, 128, 160, 192, 256, 320], lambda n: measure(lambda: cos_kou_100(Ks, n)), lambda n: 2 * n),
        ([(128, 0.45), (256, 0.32), (512, 0.22), (1024, 0.16), (2048, 0.12), (4096, 0.08), (8192, 0.055), (16384, 0.04)],
         lambda config: measure(lambda: carrmadan_fft_100(Ks, config[0], du=config[1])), refine),
    )


# =========================================================================
# (d) Vol. II, Ch. 3: First-Passage / Ruin Probability
# =========================================================================
def bench_panel_d():
    x0, mu, sig, T = 0.5, 0.10, 0.35, 2.0
    p_exact = (norm.cdf((-x0 - mu * T) / (sig * math.sqrt(T)))
               + math.exp(-2.0 * mu * x0 / (sig * sig)) * norm.cdf((-x0 + mu * T) / (sig * math.sqrt(T))))

    def laplace_ruin(q):
        gamma = (np.sqrt(mu * mu + 2.0 * sig * sig * q) + mu) / (sig * sig)
        return np.exp(-x0 * gamma) / q

    def prepare_talbot(M):
        k = np.arange(1, M, dtype=float)
        th = k * math.pi / M
        cot_th = 1.0 / np.tan(th)
        r_par = 2.0 * M / (5.0 * T)
        z = r_par * th * (cot_th + 1j)
        sigma_t = th + (th * cot_th - 1.0) * cot_th
        weights = np.exp(T * z) * (1.0 + 1j * sigma_t)
        first_weight = 0.5 * math.exp(r_par * T)

        def invert():
            s = first_weight * float(np.real(laplace_ruin(r_par)))
            s += float(np.sum(np.real(weights * laplace_ruin(z))))
            return (r_par / M) * s

        return invert

    def prepare_stehfest(N):
        M_gs = N // 2
        V = []
        for k in range(1, N + 1):
            acc = Fraction(0)
            for j in range((k + 1) // 2, min(k, M_gs) + 1):
                acc += Fraction(
                    (j ** M_gs) * math.factorial(2 * j),
                    math.factorial(M_gs - j) * math.factorial(j) * math.factorial(j - 1)
                    * math.factorial(k - j) * math.factorial(2 * j - k))
            V.append(float(((-1) ** (k + M_gs)) * acc))
        ln2_T = math.log(2.0) / T
        qs = np.arange(1, N + 1, dtype=float) * ln2_T
        weights = np.array(V)
        return lambda: ln2_T * float(np.dot(weights, np.real(laplace_ruin(qs))))

    def measure(prepare, orders):
        points = []
        for order in orders:
            elapsed, estimate = time_call(prepare(order))
            points.append((order, elapsed, abs(estimate - p_exact)))
        return points

    talbot = measure(prepare_talbot, range(4, 45, 2))
    stehfest = measure(prepare_stehfest, range(4, 33, 2))

    # 3. Reference discrete-step MC error (80,000 paths, 500 steps)
    rng = np.random.default_rng(19)
    steps, n_paths = 500, 80000
    dt, s_dt = T / steps, math.sqrt(T / steps)
    X = np.full(n_paths, x0)
    hit = np.zeros(n_paths, dtype=bool)
    for _ in range(steps):
        X += mu * dt + sig * s_dt * rng.standard_normal(n_paths)
        hit |= (X <= 0.0)
    mc_ref_err = abs(float(np.mean(hit)) - p_exact)

    return talbot, stehfest, mc_ref_err


# =========================================================================
# (e) Vol. II, Ch. 6: Differentiating a Probability d/dS0 P(S_T > K) (full range)
# =========================================================================
def bench_panel_e():
    S0, K, sig, T = 100.0, 100.0, 0.25, 0.5
    d_minus = (math.log(S0 / K) - 0.5 * sig * sig * T) / (sig * math.sqrt(T))
    exact = norm.pdf(d_minus) / (S0 * sig * math.sqrt(T))

    Ns = [500, 2000, 8000, 32000, 128000, 400000]
    n_trials, eps = 60, 0.05
    sqrt_T = math.sqrt(T)

    def malliavin(WT):
        ST = S0 * np.exp(-0.5 * sig * sig * T + sig * WT)
        return np.mean(np.where(ST > K, WT, 0.0)) / (S0 * sig * T)

    def finite_difference(WT):
        fac = np.exp(-0.5 * sig * sig * T + sig * WT)
        crossed = ((S0 + eps) * fac > K) & (S0 * fac <= K)
        return np.mean(crossed) / eps

    def measure(estimator, N):
        rng = np.random.default_rng(2026)
        start = time.perf_counter()
        errors = [estimator(sqrt_T * rng.standard_normal(N)) - exact for _ in range(n_trials)]
        return (time.perf_counter() - start) * 1000 / n_trials, math.sqrt(np.mean(np.square(errors)))

    return common_budget_sweeps(
        (Ns, lambda N: measure(malliavin, N), lambda N: 2 * N),
        (Ns, lambda N: measure(finite_difference, N), lambda N: 2 * N),
    )


# =========================================================================
# (f) Vol. III, Ch. 5: Covariance estimation on measured data
# =========================================================================
COVARIANCE_METHODS = ("Baseline · Sample covariance", "Reference · Ledoit–Wolf linear",
                      "Reference · Ledoit–Wolf nonlinear", "Vol. III · Resolvent RIE")
COVARIANCE_COLORS = (RUST, TEAL, PURPLE, NAVY)
COVARIANCE_STYLES = (":", "--", "-.", "-")
COVARIANCE_RATIOS = (0.35, 0.65)
COVARIANCE_SCALES = ("Original units", "Standardized variables")
COVARIANCE_TRIALS = 200


def pav_isotonic(y):
    blocks = [[float(v), 1] for v in y]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            tot_w = blocks[i][1] + blocks[i + 1][1]
            blocks[i] = [(blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / tot_w, tot_w]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    return np.array([val for val, cnt in blocks for _ in range(cnt)])


def analytical_shrinkage_eigs(lam, n):
    """Ledoit–Wolf (2020), §4.6, for positive eigenvalues and p < n."""
    c = len(lam) / n
    bandwidths = lam * n**(-1 / 3)
    x = (lam[:, None] - lam[None, :]) / bandwidths
    root5 = math.sqrt(5)
    kernel_shape = 1 - x**2 / 5
    kernel_scale = 3 / (4 * root5)
    density = np.mean(kernel_scale * np.maximum(kernel_shape, 0) / bandwidths, axis=1)

    # At the kernel endpoints the quadratic times the logarithm tends to zero.
    # Far away, the moment expansion avoids cancellation of the terms linear in x.
    hilbert_kernel = -0.3 * x
    central = (np.abs(x) < 50) & (np.abs(x) != root5)
    central_x = x[central]
    hilbert_kernel[central] += (kernel_scale * kernel_shape[central]
                                * np.log(np.abs((root5 - central_x) / (root5 + central_x))))
    tail = np.abs(x) >= 50
    inv = 1 / x[tail]
    u = inv**2
    hilbert_kernel[tail] = -inv * (1 + u * (1 + u * (15/7 + u * (125/21 + u * (625/33)))))
    hilbert = np.mean(hilbert_kernel / (math.pi * bandwidths), axis=1)
    scaled_lam = math.pi * c * lam
    return lam / ((scaled_lam * density)**2 + (1 - c - scaled_lam * hilbert)**2)


def covariance_trial(sample, reference, true_eigs, reference_norm):
    n, p = sample.shape
    effective_n = n - 1
    c = p / effective_n
    centered = sample - sample.mean(axis=0)
    scale = np.sum(centered**2) / (effective_n * p)
    X = centered / math.sqrt(scale * effective_n)
    S = X.T @ X
    _, s, Vh = np.linalg.svd(X, full_matrices=False)
    lam = (s**2)[::-1]
    U = Vh[::-1].T

    z = lam + 1j / math.sqrt(effective_n)
    m_hat = np.mean(1.0 / (lam[None, :] - z[:, None]), axis=1)
    xi_rie = pav_isotonic(lam / (np.abs(1.0 - c - c * z * m_hat) ** 2))
    Sigma_rie = (U * xi_rie) @ U.T

    # Match the usual estimated-mean convention of the Ledoit–Wolf implementation,
    # then put its 1/n covariance on the same 1/(n-1) scale as the other estimators.
    Sigma_lw, delta_lw = ledoit_wolf(X, assume_centered=False)
    Sigma_lw *= n
    mu_bar = float(np.mean(lam))
    xi_lw = (1.0 - delta_lw) * lam + delta_lw * mu_bar
    if np.any(lam <= 0):
        raise ValueError("The analytical nonlinear reference requires a positive sample spectrum")
    xi_ans = analytical_shrinkage_eigs(lam, effective_n)
    Sigma_ans = (U * xi_ans) @ U.T

    frobenius = np.array([np.linalg.norm(scale * estimate - reference, "fro")
                         for estimate in (S, Sigma_lw, Sigma_ans, Sigma_rie)])
    sorted_spectra = scale * np.stack((lam, xi_lw, np.sort(xi_ans), xi_rie))
    return (sorted_spectra - true_eigs) / true_eigs[-1], frobenius / reference_norm


def bench_panel_f():
    populations = load_measurements()
    results = {units: {ratio: {} for ratio in COVARIANCE_RATIOS} for units in COVARIANCE_SCALES}
    for (name, data), seed in zip(populations.items(), np.random.SeedSequence(42).spawn(len(populations))):
        rng = np.random.default_rng(seed)
        rows, p = data.shape
        sizes = {ratio: math.ceil(p / ratio) + 1 for ratio in COVARIANCE_RATIOS}
        subsets = {ratio: [rng.choice(rows, n, replace=False) for _ in range(COVARIANCE_TRIALS)]
                   for ratio, n in sizes.items()}
        for units, values in zip(COVARIANCE_SCALES, (data, data / data.std(axis=0, ddof=1))):
            reference = np.cov(values, rowvar=False)
            true_eigs = np.linalg.eigvalsh(reference)
            reference_norm = np.linalg.norm(reference, "fro")
            for ratio, indices in subsets.items():
                spectral, frobenius = zip(*(covariance_trial(values[idx], reference, true_eigs, reference_norm)
                                           for idx in indices))
                results[units][ratio][name] = (sizes[ratio], np.median(spectral, axis=0), np.stack(frobenius))
        print(f"    {name}: {rows:,} rows, {p} features, sample sizes {list(sizes.values())}", flush=True)
    return results


def plot_budget_panel(ax, budget, series, methods):
    for points, (name, fmt, color) in zip(series, methods):
        _, runtimes, errors = zip(*points)
        ax.loglog(runtimes, errors, fmt, color=color, markersize=4.5, label=name)
        config, ms, error = best_at_budget(points, budget)
        ax.plot(ms, error, "o", ms=8, mfc="none", mec=color, mew=1.2, zorder=5)
        print(f"    {name} | best at budget: {config}, {ms:.3g} ms, error {error:.3g}"
              f" | final configuration {points[-1][0]} ({points[-1][1]:.3g} ms)")
    duration = f"{budget / 1000:.2g} s" if budget >= 1000 else f"{budget:.2g} ms"
    ax.axvline(budget, color="#666666", lw=1.0, ls=":", label=f"Shared budget ({duration})")
    ax.xaxis.set_major_locator(LogLocator(numticks=7))
    ax.yaxis.set_major_locator(LogLocator(numticks=8))


def matrix_error_plot(ax, records, lo, hi, show_labels):
    offsets = np.linspace(-0.31, 0.31, len(COVARIANCE_METHODS))
    for position, (_, _, errors) in enumerate(records.values()):
        for offset, color, values in zip(offsets, COVARIANCE_COLORS, errors.T):
            y = position + offset
            pct = 100 * values
            jitter = np.linspace(-0.06, 0.06, len(pct))
            low, median, high = np.quantile(pct, [0.1, 0.5, 0.9])
            ax.scatter(pct, y + jitter, s=3, color=color, alpha=0.16, linewidths=0)
            ax.hlines(y, low, high, color=color, lw=1.2)
            ax.scatter(median, y, s=17, color=color, edgecolor="white", linewidth=0.5, zorder=4)
    ax.set_yticks(range(len(records)), list(records) if show_labels else [""] * len(records))
    ax.set_ylim(len(records) - 0.55, -0.55)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [tick for tick in (1, 3, 10, 30, 100, 300) if lo < tick < hi]
    ax.set_xticks(ticks, [str(tick) for tick in ticks])
    ax.tick_params(axis="both", which="minor", length=0)
    ax.tick_params(axis="y", length=0)
    style_ax(ax)
    ax.yaxis.grid(False)


def covariance_legend(ax):
    handles = [mpl.lines.Line2D([0], [0], color=color, ls=ls)
               for color, ls in zip(COVARIANCE_COLORS, COVARIANCE_STYLES)]
    ax.legend(handles, COVARIANCE_METHODS, frameon=False, loc="upper left", ncol=2,
              borderaxespad=0, columnspacing=1.2)


def plot_covariance_panel(panel, results):
    grid = panel.subgridspec(4, 2, height_ratios=[0.1, 1, 1, 0.34], hspace=0.11, wspace=0.09)
    heading = panel.get_gridspec().figure.add_subplot(grid[0, :])
    heading.set_axis_off()
    heading.set_title("(f) Covariance estimation on measured data", loc="left", fontweight="bold")
    all_errors = [errors for by_ratio in results.values() for datasets in by_ratio.values()
                  for _, _, errors in datasets.values()]
    lo = 90 * min(errors.min() for errors in all_errors)
    hi = 110 * max(errors.max() for errors in all_errors)
    fig = heading.figure
    for i, (units, by_ratio) in enumerate(results.items()):
        for j, (ratio, records) in enumerate(by_ratio.items()):
            ax = fig.add_subplot(grid[i + 1, j])
            matrix_error_plot(ax, records, lo, hi, show_labels=j == 0)
            ax.set_title(f"{units} · {ratio:.2f}", loc="left", fontsize=8)
    legend_ax = fig.add_subplot(grid[3, :])
    legend_ax.set_axis_off()
    legend_ax.set_title(r"Relative Frobenius error (%) · ratio $p/(n-1)$", fontsize=8.9, pad=5)
    covariance_legend(legend_ax)


def save_covariance_spectra(results):
    ratio = COVARIANCE_RATIOS[-1]
    chosen_units = COVARIANCE_SCALES[-1]
    records = results[chosen_units][ratio]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.3), layout="constrained")
    for ax, (name, (n, medians, _)) in zip(axes.flat, records.items()):
        ax.axhline(0, color=BLACK, lw=0.85)
        ranks = np.arange(1, medians.shape[1] + 1)
        for error, color, ls in zip(medians, COVARIANCE_COLORS, COVARIANCE_STYLES):
            ax.plot(ranks, 100 * error, color=color, ls=ls, lw=1.8)
        ax.set_yscale("symlog", linthresh=0.1)
        ax.set_title(f"{name} · {len(ranks)} variables · {n} rows per sample", loc="left")
        ax.set_xlabel("Eigenvalue rank (ascending)")
        ax.set_ylabel("Median signed error (% of largest true eigenvalue)")
        style_ax(ax)
    covariance_legend(axes[-1, 0])
    legend = axes[-1, 0].get_legend()
    legend.set_bbox_to_anchor((0, -0.25))
    fig.suptitle(rf"Eigenvalue errors on standardized measurements · $p/(n-1)\approx {ratio}$")
    fig.savefig(SPECTRUM_PNG, dpi=185, facecolor="white")
    plt.close(fig)


def main():
    print("Running six-panel benchmark", flush=True)
    rs, expm_err, dd_err, mc_err, expm_ms = bench_panel_a()
    b_budget, b_series = bench_panel_b()
    c_budget, c_series = bench_panel_c()
    d_tal, d_gs, d_mc = bench_panel_d()
    e_budget, e_series = bench_panel_e()
    print("  (f) Covariance estimation on measured data", flush=True)
    covariance_results = bench_panel_f()

    print(f"  (a) r={rs[-1]:.0e}: expm={expm_err[-1]:.2e}, divided differences={dd_err[-1]:.2e}")
    for method, points in (("Talbot", d_tal), ("Gaver–Stehfest", d_gs)):
        best_n, _, best_error = min(points, key=lambda point: point[2])
        print(f"  (d) {method}: min {best_error:.2e} at {best_n}, final {points[-1][2]:.2e} at {points[-1][0]}")
    d_budget = max(ms for points in (d_tal, d_gs) for _, ms, _ in points)
    print(f"      Shared inversion budget: {d_budget * 1000:.1f} µs, with nodes and weights prepared")
    for method, points in (("Talbot", d_tal), ("Gaver–Stehfest", d_gs)):
        order, ms, error = best_at_budget(points, d_budget)
        print(f"      {method}: {order} evaluations, {ms * 1000:.1f} µs, error {error:.2e}")
    print(f"      Discrete Monte Carlo: {d_mc:.2e}")
    print(f"  (f) Relative Frobenius error, median [10th, 90th percentile], {COVARIANCE_TRIALS} subsets per condition")
    for units, by_ratio in covariance_results.items():
        for ratio, datasets in by_ratio.items():
            print(f"    {units}, p/(n-1) ≈ {ratio}")
            for name, (n, _, errors) in datasets.items():
                quantiles = np.quantile(100 * errors, [0.1, 0.5, 0.9], axis=0)
                intervals = ", ".join(f"{median:.2f} [{lo:.2f}, {hi:.2f}]" for lo, median, hi in quantiles.T)
                print(f"      {name} (n={n}): {intervals}")

    fig = plt.figure(figsize=(11.2, 11.0), layout="constrained")
    fig.get_layout_engine().set(h_pad=0.08, w_pad=0.07, hspace=0.12, wspace=0.09)
    grid = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.55])
    a, b, c, d, e = [fig.add_subplot(grid[i, j]) for i, j in [(0, 0), (0, 1), (1, 0), (1, 1), (2, 0)]]
    plot_covariance_panel(grid[2, 1], covariance_results)

    print("  (b) Yields at 1, 2, 5 and 10 years")
    plot_budget_panel(b, b_budget, b_series, [
        ("Vol. II · Affine ODE (RK4)", "o-", NAVY), ("Baseline · Monte Carlo", "s--", RUST),
    ])
    print("  (c) European call prices")
    plot_budget_panel(c, c_budget, c_series, [
        ("Vol. II · Corrected Mellin", "o-", NAVY), ("Reference · Fang–Oosterlee COS", "^-.", TEAL),
        ("Reference · Carr–Madan FFT", "s--", RUST),
    ])
    print("  (e) Threshold sensitivity")
    plot_budget_panel(e, e_budget, e_series, [
        ("Vol. II · Malliavin weight", "o-", NAVY), ("Baseline · Paired finite difference", "s--", RUST),
    ])

    a.loglog(rs, expm_err, "o-", ms=4, color=NAVY, label=f"Vol. I · Matrix exp. ({expm_ms:.2g} ms)")
    a.loglog(rs, dd_err, "^-.", ms=4, color=RUST, label="Baseline · Divided differences")
    a.loglog(rs, mc_err, "s--", ms=4, color=TEAL, label="Baseline · Monte Carlo")
    a.invert_xaxis()
    a.set_xticks([1e-1, 1e-4, 1e-7, 1e-10, 1e-14])
    a.yaxis.set_major_locator(LogLocator(numticks=7))
    a.set_title(r"(a) Fourth moment of a time average", loc="left", fontweight="bold")
    a.set_xlabel(r"GBM drift $r$")
    a.set_ylabel("Relative error")

    b.set_title("(b) Regime-switching CIR yields with jumps", loc="left", fontweight="bold")
    b.set_xlabel("Time for four maturities (ms)")
    b.set_ylabel("Maximum yield error (bps)")

    c.set_title("(c) European calls in Kou's jump-diffusion model", loc="left", fontweight="bold")
    c.set_xlabel("Time for 100 strikes (ms)")
    c.set_ylabel("Maximum absolute price error")

    for points, fmt, color, name in ((d_tal, "o-", NAVY, "Vol. II · Resolvent + Talbot"),
                                      (d_gs, "^-.", PURPLE, "Reference · Gaver–Stehfest")):
        orders, _, errors = zip(*points)
        d.semilogy(orders, errors, fmt, ms=4, color=color, label=f"{name} · through {orders[-1]}")
    d.axhline(d_mc, color=RUST, ls="--", label="Baseline · Discrete Monte Carlo")
    d.set_xticks([4, 12, 20, 28, 36, 44])
    d.yaxis.set_major_locator(LogLocator(numticks=7))
    d.set_title("(d) First-passage probability", loc="left", fontweight="bold")
    d.set_xlabel("Laplace transform evaluations")
    d.set_ylabel("Absolute probability error")

    e.set_title("(e) Sensitivity of an exceedance probability", loc="left", fontweight="bold")
    e.set_xlabel("Time per estimate (ms)")
    e.set_ylabel("Sensitivity RMSE (60 trials)")

    for ax in (a, b, c, d, e):
        style_ax(ax)
        ax.margins(x=0.07, y=0.09)
        ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.22),
                  ncol=2, borderaxespad=0, columnspacing=1.2, handletextpad=0.55)

    fig.suptitle("Six numerical comparisons in stochastic calculus", fontsize=15, color=NAVY, fontweight="bold")
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=185, facecolor="white")
    plt.close(fig)
    save_covariance_spectra(covariance_results)
    print(f"Saved {OUT_PNG}")
    print(f"Saved {SPECTRUM_PNG}")


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
