"""Reproducible CPU showcase of six concrete techniques derived across all three
volumes of *Functional Methods in Stochastic Calculus*, compared against classical
and tuned state-of-the-art (SOTA) baselines:
  (a) Vol. I, Ch. 4-5: Exact 4th moment of a time-average E[A_T^4] as r -> 0
  (b) Vol. II, Ch. 1:  2-regime CIR yield curve with transition jumps (1-10Y)
  (c) Vol. II, Ch. 2:  Vanilla European call E[(S_T - K)_+] (100 strikes, heavy tails)
  (d) Vol. II, Ch. 3:  First-passage / ruin probability P(tau_0 <= T) via Laplace resolvent
  (e) Vol. II, Ch. 6:  Differentiating a threshold probability d/dS_0 P(S_T > K) in MC
  (f) Vol. III, Ch. 5: Denoising a 120 x 120 sample covariance matrix (n = 240, c = 0.5)

Generates docs/benchmarks/trilogy_techniques.png.
"""
import math
import time
from pathlib import Path
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.stats import norm
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, LogLocator

mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.3,
    "axes.titlesize": 9.7,
    "axes.labelsize": 8.9,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "legend.fontsize": 7.4,
    "axes.linewidth": 0.75,
    "lines.linewidth": 1.65,
})

NAVY = "#142740"
TEAL = "#137A63"
RUST = "#C44E18"
GOLD = "#B07D2B"
PURPLE = "#6A3D9A"
BLACK = "#1A1A1A"

ROOT = Path(__file__).resolve().parent.parent
OUT_PNG = ROOT / "docs" / "benchmarks" / "trilogy_techniques.png"


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", linestyle=":", linewidth=0.5, alpha=0.55, color="#888888")


# =========================================================================
# (a) Vol. I, Ch. 4-5: Exact 4th moment E[A_T^4] of time-average as r -> 0
# =========================================================================
def bench_panel_a():
    sig, T = 0.20, 1.0
    rs = np.logspace(-1, -12, 12)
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
    _ = expm(T * L0)
    t0 = time.perf_counter()
    for _ in range(400):
        _ = (expm(T * L0) @ p0)[4]
    expm_ms = (time.perf_counter() - t0) * 1000.0 / 400

    for r in rs:
        kap = [j * r + 0.5 * j * (j - 1) * sig * sig for j in range(5)]
        L = np.zeros((5, 5))
        for k in range(5):
            j = 4 - k
            L[k, k] = kap[j]
            if k >= 1:
                L[k, k - 1] = k
        M_ref = np.eye(5)
        term = np.eye(5)
        for m in range(1, 28):
            term = (term @ (T * L)) / m
            M_ref += term
        exact_m4 = float((M_ref @ p0)[4])

        val_expm = float((expm(T * L) @ p0)[4])
        expm_err.append(max(abs(val_expm - exact_m4) / exact_m4, 1e-16))

        dd_val = 0.0
        for j in range(5):
            prod = 1.0
            for i in range(5):
                if i != j:
                    prod *= (kap[j] - kap[i])
            dd_val += math.exp(T * kap[j]) / prod
        dd_val *= 24.0
        dd_err.append(max(abs(dd_val - exact_m4) / exact_m4, 1e-16))

        S = np.exp(np.cumsum((r - 0.5 * sig * sig) * dt + sig * s_dt * Z_mc, axis=1))
        A = (0.5 + np.sum(S[:, :-1], axis=1) + 0.5 * S[:, -1]) * dt
        mc_err.append(abs(float(np.mean(A ** 4)) - exact_m4) / exact_m4)

    return rs, expm_err, dd_err, mc_err, expm_ms


# =========================================================================
# (b) Vol. II, Ch. 1: 2-Regime CIR Yield Curve + Transition Jumps (1-10Y)
# =========================================================================
def solve_2reg_rk4(n_steps, Tmax=10.0):
    a, r1, r2, xi = 0.35, 0.02, 0.05, 0.08
    q12, q21, eta_j = 0.15, 0.40, 50.0
    h = Tmax / n_steps
    b = 0.0
    v = np.array([1.0, 1.0])

    def rhs(b_, v_):
        db = 0.5 * xi * xi * b_ * b_ - a * b_ - 1.0
        m12 = eta_j / (eta_j - b_)
        A = np.array([[a * r1 * b_ - q12, q12 * m12], [q21, a * r2 * b_ - q21]])
        return db, A @ v_

    out = {}
    for k in range(1, n_steps + 1):
        k1b, k1v = rhs(b, v)
        k2b, k2v = rhs(b + 0.5 * h * k1b, v + 0.5 * h * k1v)
        k3b, k3v = rhs(b + 0.5 * h * k2b, v + 0.5 * h * k2v)
        k4b, k4v = rhs(b + h * k3b, v + h * k3v)
        b += (h / 6.0) * (k1b + 2 * k2b + 2 * k3b + k4b)
        v += (h / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v)
        t_now = k * h
        for T in (1, 2, 5, 10):
            if abs(t_now - T) < 1e-9:
                out[T] = (b, v.copy())
    return {T: -math.log(math.exp(out[T][0] * 0.025) * out[T][1][0]) / T for T in (1, 2, 5, 10)}


def bench_panel_b():
    y_ref = solve_2reg_rk4(2000)
    ode_ms, ode_err = [], []
    for n_steps in [10, 20, 40, 80, 160]:
        _ = solve_2reg_rk4(n_steps)
        t0 = time.perf_counter()
        for _ in range(40):
            y = solve_2reg_rk4(n_steps)
        ode_ms.append((time.perf_counter() - t0) * 1000.0 / 40)
        ode_err.append(max(max(abs(y[T] - y_ref[T]) * 1e4 for T in y_ref), 1e-9))

    mc_ms, mc_err = [], []
    rng = np.random.default_rng(7)
    a, r1, r2, xi, q12, q21, eta_j = 0.35, 0.02, 0.05, 0.08, 0.15, 0.40, 50.0
    steps, dt = 200, 10.0 / 200
    s_dt = math.sqrt(dt)
    for n_paths in [1000, 5000, 20000, 80000]:
        t0 = time.perf_counter()
        r = np.full(n_paths, 0.025)
        reg = np.zeros(n_paths, dtype=np.int8)
        int_r = np.zeros(n_paths)
        P_est = {}
        for k in range(1, steps + 1):
            rp = np.maximum(r, 0.0)
            int_r += rp * dt
            rbar = np.where(reg == 0, r1, r2)
            r = rp + a * (rbar - rp) * dt + xi * np.sqrt(rp) * s_dt * rng.standard_normal(n_paths)
            u = rng.random(n_paths)
            sw12 = (reg == 0) & (u < q12 * dt)
            sw21 = (reg == 1) & (u < q21 * dt)
            if np.any(sw12):
                r[sw12] += rng.exponential(1.0 / eta_j, size=int(np.sum(sw12)))
                reg[sw12] = 1
            reg[sw21] = 0
            t_now = k * dt
            for T in (1, 2, 5, 10):
                if abs(t_now - T) < 1e-9:
                    P_est[T] = float(np.mean(np.exp(-int_r)))
        y_mc = {T: -math.log(P_est[T]) / T for T in (1, 2, 5, 10)}
        mc_ms.append((time.perf_counter() - t0) * 1000.0)
        mc_err.append(max(abs(y_mc[T] - y_ref[T]) * 1e4 for T in y_ref))
    return (ode_ms, ode_err), (mc_ms, mc_err)


# =========================================================================
# (c) Vol. II, Ch. 2: Vanilla European Call E[(S_T - K)_+] (100 strikes, heavy tails)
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
    Tper = 2.0 * math.pi / du
    return phi1 - (I_du - (Ks * phi0 + phi1) / (math.exp(0.5 * Tper) - 1.0))


def bench_panel_c():
    Ks = np.linspace(70.0, 140.0, 100)
    C_ref = trilogy_mellin_100(Ks, n_pos=400, du=0.12)
    tri_ms, tri_err = [], []
    for n_pos, du in [(12, 0.85), (20, 0.65), (32, 0.52), (48, 0.42), (72, 0.35), (104, 0.29), (140, 0.25)]:
        _ = trilogy_mellin_100(Ks, n_pos, du)
        t0 = time.perf_counter()
        for _ in range(400):
            C = trilogy_mellin_100(Ks, n_pos, du)
        tri_ms.append((time.perf_counter() - t0) * 1000.0 / 400)
        tri_err.append(max(float(np.max(np.abs(C - C_ref))), 1e-14))

    cos_ms, cos_err = [], []
    for N in [32, 64, 96, 128, 160, 192, 256]:
        _ = cos_kou_100(Ks, N)
        t0 = time.perf_counter()
        for _ in range(400):
            C = cos_kou_100(Ks, N)
        cos_ms.append((time.perf_counter() - t0) * 1000.0 / 400)
        cos_err.append(max(float(np.max(np.abs(C - C_ref))), 1e-14))

    cm_ms, cm_err = [], []
    for N, du in [(128, 0.45), (256, 0.32), (512, 0.22), (1024, 0.16), (2048, 0.12), (4096, 0.08)]:
        _ = carrmadan_fft_100(Ks, N, alpha=0.60, du=du)
        t0 = time.perf_counter()
        for _ in range(400):
            C = carrmadan_fft_100(Ks, N, alpha=0.60, du=du)
        cm_ms.append((time.perf_counter() - t0) * 1000.0 / 400)
        cm_err.append(max(float(np.max(np.abs(C - C_ref))), 1e-14))

    cm_bad = float(np.max(np.abs(carrmadan_fft_100(Ks, 1024, alpha=1.5, du=0.12) - C_ref)))
    return (tri_ms, tri_err), (cos_ms, cos_err), (cm_ms, cm_err), cm_bad


# =========================================================================
# (d) Vol. II, Ch. 3: First-Passage / Ruin Probability P(tau_0 <= T)
# =========================================================================
def bench_panel_d():
    x0, mu, sig, T = 0.5, 0.10, 0.35, 2.0
    # Exact reflection-principle formula
    p_exact = (norm.cdf((-x0 - mu * T) / (sig * math.sqrt(T)))
               + math.exp(-2.0 * mu * x0 / (sig * sig)) * norm.cdf((-x0 + mu * T) / (sig * math.sqrt(T))))

    def laplace_ruin(q):
        gamma = (np.sqrt(mu * mu + 2.0 * sig * sig * q) + mu) / (sig * sig)
        return np.exp(-x0 * gamma) / q

    # 1. This work: Resolvent + Fixed Talbot C_T (vectorized)
    tal_ms, tal_err = [], []
    for M in [6, 8, 10, 12, 16, 20, 24]:
        k = np.arange(1, M, dtype=float)
        th = k * math.pi / M
        cot_th = 1.0 / np.tan(th)
        r_par = 2.0 * M / (5.0 * T)
        z = r_par * th * (cot_th + 1j)
        sigma_t = th + (th * cot_th - 1.0) * cot_th
        _ = laplace_ruin(z)
        reps = 1500
        t0 = time.perf_counter()
        for _ in range(reps):
            s = 0.5 * math.exp(r_par * T) * float(np.real(laplace_ruin(r_par)))
            s += float(np.sum(np.real(np.exp(T * z) * laplace_ruin(z) * (1.0 + 1j * sigma_t))))
            val = (r_par / M) * s
        tal_ms.append((time.perf_counter() - t0) * 1000.0 / reps)
        tal_err.append(max(abs(val - p_exact), 1e-14))

    # 2. SOTA Laplace: Gaver-Stehfest
    gs_ms, gs_err = [], []
    for N in [4, 6, 8, 10, 12, 14, 16, 18]:
        M_gs = N // 2
        V = np.array([
            ((-1) ** (k + M_gs)) * sum(
                (j ** M_gs) * math.factorial(2 * j) / (
                    math.factorial(M_gs - j) * math.factorial(j) * math.factorial(j - 1)
                    * math.factorial(k - j) * math.factorial(2 * j - k))
                for j in range((k + 1) // 2, min(k, M_gs) + 1))
            for k in range(1, N + 1)
        ], dtype=float)
        ln2_T = math.log(2.0) / T
        qs = np.arange(1, N + 1, dtype=float) * ln2_T
        _ = laplace_ruin(qs)
        reps = 1500
        t0 = time.perf_counter()
        for _ in range(reps):
            val = ln2_T * float(np.dot(V, np.real(laplace_ruin(qs))))
        gs_ms.append((time.perf_counter() - t0) * 1000.0 / reps)
        gs_err.append(max(abs(val - p_exact), 1e-14))

    # 3. Baseline: Discrete-step Monte Carlo (250 steps/yr = 500 steps)
    rng = np.random.default_rng(19)
    steps = 500
    dt, s_dt = T / steps, math.sqrt(T / steps)
    mc_ms, mc_err = [], []
    for n_paths in [1000, 5000, 20000, 80000]:
        t0 = time.perf_counter()
        X = np.full(n_paths, x0)
        hit = np.zeros(n_paths, dtype=bool)
        for _ in range(steps):
            X += mu * dt + sig * s_dt * rng.standard_normal(n_paths)
            hit |= (X <= 0.0)
        p_mc = float(np.mean(hit))
        mc_ms.append((time.perf_counter() - t0) * 1000.0)
        mc_err.append(abs(p_mc - p_exact))

    return (tal_ms, tal_err), (gs_ms, gs_err), (mc_ms, mc_err)


# =========================================================================
# (e) Vol. II, Ch. 6: Differentiating a Threshold Probability d/dS0 P(S_T > K)
# =========================================================================
def bench_panel_e():
    S0, K, sig, T = 100.0, 100.0, 0.25, 0.5
    d_minus = (math.log(S0 / K) - 0.5 * sig * sig * T) / (sig * math.sqrt(T))
    exact = norm.pdf(d_minus) / (S0 * sig * math.sqrt(T))

    rng = np.random.default_rng(2026)
    Ns = [1000, 4000, 16000, 64000, 200000]
    n_trials, eps = 60, 0.05
    mal_ms, mal_rmse, fd_ms, fd_rmse = [], [], [], []
    for N in Ns:
        errs_m = []
        t0 = time.perf_counter()
        for _ in range(n_trials):
            WT = math.sqrt(T) * rng.standard_normal(N)
            ST = S0 * np.exp(-0.5 * sig * sig * T + sig * WT)
            errs_m.append(float(np.mean((ST > K) * WT / (S0 * sig * T))) - exact)
        mal_ms.append((time.perf_counter() - t0) * 1000.0 / n_trials)
        mal_rmse.append(math.sqrt(float(np.mean(np.square(errs_m)))))

        errs_f = []
        t0 = time.perf_counter()
        for _ in range(n_trials):
            fac = np.exp(-0.5 * sig * sig * T + sig * math.sqrt(T) * rng.standard_normal(N))
            est_f = float(np.mean(((S0 + eps) * fac > K).astype(float) - (S0 * fac > K).astype(float)) / eps)
            errs_f.append(est_f - exact)
        fd_ms.append((time.perf_counter() - t0) * 1000.0 / n_trials)
        fd_rmse.append(math.sqrt(float(np.mean(np.square(errs_f)))))

    return (mal_ms, mal_rmse), (fd_ms, fd_rmse)


# =========================================================================
# (f) Vol. III, Ch. 5: Denoising a 120 x 120 Sample Covariance Matrix (n = 240)
# =========================================================================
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
    out = []
    for val, cnt in blocks:
        out.extend([val] * cnt)
    return np.array(out)


def bench_panel_f():
    p, n = 120, 240
    c = p / n
    true_eigs = np.ones(p)
    true_eigs[-3:] = [3.5, 5.5, 8.5]
    Sigma = np.diag(true_eigs)

    rng = np.random.default_rng(42)
    X = rng.standard_normal((n, p)) * np.sqrt(true_eigs)
    S = (X.T @ X) / n
    lam, U = np.linalg.eigh(S)

    z = lam + 1j / math.sqrt(n)
    m_hat = np.mean(1.0 / (lam[None, :] - z[:, None]), axis=1)
    xi_rie = pav_isotonic(lam / (np.abs(1.0 - c - c * z * m_hat) ** 2))
    Sigma_rie = (U * xi_rie) @ U.T

    mu_bar = float(np.mean(lam))
    num = float(np.sum((S - Sigma) * (S - mu_bar * np.eye(p))))
    den = float(np.sum((S - mu_bar * np.eye(p)) ** 2))
    delta_lw = max(0.0, min(1.0, num / den))
    xi_lw = (1.0 - delta_lw) * lam + delta_lw * mu_bar
    Sigma_lw = (U * xi_lw) @ U.T

    return (true_eigs, lam, xi_lw, xi_rie,
            float(np.linalg.norm(S - Sigma, "fro")),
            float(np.linalg.norm(Sigma_lw - Sigma, "fro")),
            float(np.linalg.norm(Sigma_rie - Sigma, "fro")))


def main():
    print("Running 6-panel README showcase benchmarks ...")
    rs, expm_err, dd_err, mc_err, expm_ms = bench_panel_a()
    (b_om, b_oe), (b_mm, b_me) = bench_panel_b()
    (c_tm, c_te), (c_cm, c_ce), (c_fm, c_fe), c_bad = bench_panel_c()
    (d_tm, d_te), (d_gm, d_ge), (d_mm, d_me) = bench_panel_d()
    (e_mm, e_me), (e_fm, e_fe) = bench_panel_e()
    true_eigs, lam, xi_lw, xi_rie, frob_s, frob_lw, frob_rie = bench_panel_f()

    print(f"  (a) Time-avg E[A_T^4]: expm={expm_ms:.3f} ms ({expm_err[-1]:.1e}) | div-diff={dd_err[-1]:.2e}")
    print(f"  (b) 2-regime yield   : ODE={b_om[-1]:.2f} ms ({b_oe[-1]:.2e} bps) | MC={b_mm[-1]:.1f} ms ({b_me[-1]:.2f} bps)")
    print(f"  (c) European call    : Mellin={c_tm[-1]:.3f} ms ({c_te[-1]:.2e}) | COS={c_cm[-1]:.3f} ms ({c_ce[-1]:.2e}) | CM={c_fm[-1]:.3f} ms ({c_fe[-1]:.2e})")
    print(f"  (d) Ruin prob.       : Talbot={d_tm[-1]:.3f} ms ({d_te[-1]:.2e}) | GS best={min(d_ge):.2e} | MC={d_mm[-1]:.1f} ms ({d_me[-1]:.2e})")
    print(f"  (e) Prob. sensitivity: Malliavin={e_mm[-1]:.2f} ms ({e_me[-1]:.2e}) | FD={e_fm[-1]:.2f} ms ({e_fe[-1]:.2e})")
    print(f"  (f) Covariance 120x120: Sample={frob_s:.2f}, LW={frob_lw:.2f}, RIE={frob_rie:.2f} (-{(1-frob_rie/frob_s)*100:.1f}%)")

    fig, axes = plt.subplots(3, 2, figsize=(12.0, 11.2))

    # (a) Exact 4th moment of time-average as r -> 0
    ax = axes[0, 0]
    ax.loglog(rs, expm_err, "o-", color=NAVY, lw=2.1, label=rf"This work: $\exp[T\mathbf{{L}}]$ ($5\times 5$, {expm_ms:.2f} ms)")
    ax.loglog(rs, dd_err, "^-.", color=RUST, label="Classical: closed-form divided differences")
    ax.loglog(rs, mc_err, "s--", color=TEAL, label="Baseline: Monte Carlo (150k paths)")
    ax.set_xlim(3e-1, 3e-13)
    ax.set_ylim(1e-17, 5e1)
    ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=7))
    ax.set_title(r"(a) Vol. I — Exact Moment of a Time-Average $\mathrm{E}[A_T^4]$ as $r \to 0$", fontweight="bold")
    ax.set_xlabel(r"Drift parameter $r$ (decreasing $\rightarrow$)")
    ax.set_ylabel(r"Relative error on $\mathrm{E}[A_T^4]$")
    ax.legend(frameon=False, loc="upper left")
    style_ax(ax)

    # (b) 2-Regime CIR Yield Curve + Transition Jumps (1-10Y)
    ax = axes[0, 1]
    ax.loglog(b_om, b_oe, "o-", color=NAVY, lw=2.1, label=r"This work: Coupled affine ODE ($\dot{b}, \dot{\mathbf{v}}$)")
    ax.loglog(b_mm, b_me, "s--", color=RUST, label="Baseline: Regime-switching CIR Monte Carlo")
    ax.set_xlim(0.2, 800.0)
    ax.set_ylim(1e-7, 20.0)
    ax.xaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30, 100, 300]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.3", "1", "3", "10", "30", "100", "300"]))
    ax.set_title("(b) Vol. II — 2-Regime Yield Curve with Transition Jumps (1–10Y)", fontweight="bold")
    ax.set_xlabel("Runtime for full curve (ms)")
    ax.set_ylabel("Max yield error (bps)")
    ax.legend(frameon=False, loc="lower right")
    style_ax(ax)

    # (c) Vanilla European Call (100 strikes, heavy tails)
    ax = axes[1, 0]
    ax.loglog(c_tm, c_te, "o-", color=NAVY, lw=2.1, label=r"This work: Mellin $I_{\Delta u}^c$ ($R=1/2$, zero $\alpha$)")
    ax.loglog(c_cm, c_ce, "^-.", color=TEAL, label="SOTA: Fang–Oosterlee COS (Put–Call Parity)")
    ax.loglog(c_fm, c_fe, "s--", color=RUST, label=r"SOTA: Carr–Madan FFT (optimal $\alpha=0.60$)")
    ax.axhline(c_bad, color=GOLD, ls=":", lw=1.3, label=r"SOTA default: Carr–Madan ($\alpha=1.5$ fails)")
    ax.set_xlim(0.08, 1.35)
    ax.set_ylim(2e-14, 1.5e2)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.3, 0.5, 0.8, 1.2]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.1", "0.2", "0.3", "0.5", "0.8", "1.2"]))
    ax.set_title(r"(c) Vol. II — Vanilla European Call $\mathrm{E}[(S_T - K)_+]$ (Heavy Tails)", fontweight="bold")
    ax.set_xlabel("Runtime for 100 strikes (ms)")
    ax.set_ylabel("Max pricing error")
    ax.legend(frameon=False, loc="lower left")
    style_ax(ax)

    # (d) First-Passage / Ruin Probability P(tau_0 <= T) via Analytic Laplace Inversion
    ax = axes[1, 1]
    ax.loglog(d_tm, d_te, "o-", color=NAVY, lw=2.1, label=r"This work: Resolvent + Fixed Talbot $\mathcal{C}_{\mathrm{T}}$")
    ax.loglog(d_gm, d_ge, "^-.", color=PURPLE, label="SOTA: Gaver–Stehfest Laplace inversion")
    ax.loglog(d_mm, d_me, "s--", color=RUST, label="Baseline: Discrete-step Monte Carlo (500 steps)")
    ax.set_xlim(0.004, 700.0)
    ax.set_ylim(3e-15, 1.0)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.01", "0.1", "1", "10", "100"]))
    ax.set_title(r"(d) Vol. II — First-Passage / Ruin Probability $\mathrm{P}(\tau_0 \leq T)$", fontweight="bold")
    ax.set_xlabel("Runtime (ms)")
    ax.set_ylabel("Absolute probability error")
    ax.legend(frameon=False, loc="lower right")
    style_ax(ax)

    # (e) Sensitivity of a Threshold Probability d/dS0 P(S_T > K)
    ax = axes[2, 0]
    ax.loglog(e_mm, e_me, "o-", color=NAVY, lw=2.1, label="This work: Malliavin smooth weight (1 eval/path)")
    ax.loglog(e_fm, e_fe, "s--", color=RUST, label=r"Classical: Finite diff. bump ($\varepsilon=0.05$, 2 evals/path)")
    ax.set_xlim(0.025, 9.0)
    ax.set_ylim(4e-5, 3.5e-2)
    ax.xaxis.set_major_locator(FixedLocator([0.03, 0.1, 0.3, 1, 3, 8]))
    ax.xaxis.set_major_formatter(FixedFormatter(["0.03", "0.1", "0.3", "1", "3", "8"]))
    ax.set_title(r"(e) Vol. II — Differentiating a Probability $\partial_{S_0}\mathrm{P}(S_T > K)$ (MC)", fontweight="bold")
    ax.set_xlabel("Runtime per estimate (ms)")
    ax.set_ylabel("Sensitivity RMSE (60 trials)")
    ax.legend(frameon=False, loc="lower left")
    style_ax(ax)

    # (f) Denoising a 120 x 120 Sample Covariance Matrix (log y-scale shows BOTH bulk & spikes!)
    ax = axes[2, 1]
    idx = np.arange(1, len(lam) + 1)
    ax.semilogy(idx, true_eigs, "--", color=BLACK, lw=1.35, label=r"Ground truth: true eigenvalues of $\mathbf{\Sigma}$")
    ax.semilogy(idx, lam, ":", color=RUST, lw=1.8, label=rf"Raw sample $\mathbf{{S}}$ (Frob. err. {frob_s:.1f})")
    ax.semilogy(idx, xi_lw, "-.", color=TEAL, lw=1.55, label=rf"SOTA linear: Ledoit–Wolf (Frob. err. {frob_lw:.1f})")
    ax.semilogy(idx, xi_rie, "-", color=NAVY, lw=2.2, label=rf"This work: Resolvent RIE (Frob. err. {frob_rie:.1f}, $-{(1-frob_rie/frob_s)*100:.0f}\%$)")
    ax.set_xlim(0, 123)
    ax.set_ylim(0.08, 14.0)
    ax.yaxis.set_major_locator(FixedLocator([0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]))
    ax.yaxis.set_major_formatter(FixedFormatter(["0.1", "0.25", "0.5", "1", "2", "4", "8"]))
    ax.set_title(r"(f) Vol. III — Denoising a $120\times 120$ Sample Covariance Matrix ($n=240$)", fontweight="bold")
    ax.set_xlabel(r"Sorted eigenvalue index $i = 1, \dots, 120$")
    ax.set_ylabel(r"Eigenvalue $\lambda_i$ (log scale)")
    ax.legend(frameon=False, loc="upper left")
    style_ax(ax)

    fig.suptitle("Six Concrete Techniques Built from the Framework vs. Classical & SOTA Methods",
                 fontsize=11.8, fontweight="bold", y=0.992, color=NAVY)
    fig.text(0.5, 0.964,
             "Solid dark-blue curves: methods derived in these volumes   |   Dashed / dotted curves: classical & tuned SOTA rivals",
             ha="center", fontsize=8.7, color="#333333")
    fig.text(0.5, 0.004,
             "Single-core float64 CPU measurements (benchmarks/trilogy_techniques.py). Panels (a)–(e): lower / lower-left is better; Panel (f): closer to true spectrum is better.",
             ha="center", fontsize=8.0, color="#555555", style="italic")
    fig.tight_layout(rect=[0, 0.02, 1, 0.952], h_pad=1.5, w_pad=1.7)
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
