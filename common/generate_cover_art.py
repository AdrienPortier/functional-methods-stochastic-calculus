"""Generate 3 cohesive, pure-vector mathematical cover illustrations in ONE unified series ink
(Prussian Blue #1B3B6F) for the three-volume trilogy:
- Volume I   (cover_art_vol1.pdf): Hilbert-space stochastic sewing — dyadic refinement & shrinking defect triangles
- Volume II  (cover_art_vol2.pdf): Exact trapezoidal aliasing & operator duality bracket I^c_{du} <= I <= I_{du}
- Volume III (cover_art_vol3.pdf): Voiculescu-Stieltjes dual integral & free alpha-stable spectral densities.
Pure vector PDFs (infinitely sharp at any zoom), zero axes, zero clutter.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
BG = "#1B3B6F"


def make_vol1_sewing():
    """Vol I: Hilbert-space stochastic sewing dyadic chords & shrinking defect triangles + jump."""
    out = BASE / "Volume_I" / "figures" / "cover_art_vol1.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6.8, 3.6), facecolor=BG)
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.90], facecolor=BG)
    rng = np.random.default_rng(29)
    n = 257  # 2^8 + 1
    t = np.linspace(0.0, 1.0, n)
    dt = t[1] - t[0]

    for _ in range(14):
        wb = np.concatenate([[0.0], np.cumsum(np.sqrt(dt) * rng.normal(size=n - 1))])
        ax.plot(t, 0.72 * wb, color="#A8C7E5", lw=0.4, alpha=0.11)

    raw = np.concatenate([[0.0], np.cumsum(np.sqrt(dt) * rng.normal(size=n - 1))])
    w = 0.70 * (raw - t * raw[-1]) + 0.84 * np.sin(1.25 * np.pi * t) - 0.16 * np.sin(3.0 * np.pi * t)

    for coarse, fine, alpha_f in [(128, 64, 0.09), (64, 32, 0.13), (32, 16, 0.16)]:
        idx_c = np.arange(0, n, coarse)
        idx_f = np.arange(0, n, fine)
        yc = np.interp(t[idx_f], t[idx_c], w[idx_c])
        ax.fill_between(t[idx_f], yc, w[idx_f], color="#DCEBF7", alpha=alpha_f, lw=0)

    for step, alpha, lw, ls in [(128, 0.32, 0.75, "--"), (64, 0.50, 0.85, "-"), (32, 0.70, 0.95, "-")]:
        idx = np.arange(0, n, step)
        ax.plot(t[idx], w[idx], color="#B8D4EE", lw=lw, ls=ls, alpha=alpha)
        ax.scatter(t[idx], w[idx], s=18 if step == 128 else (11 if step == 64 else 6),
                   color="#FFFFFF", alpha=min(1.0, alpha + 0.25), zorder=5)

    for xi, yi in zip(t[np.arange(0, n, 64)], w[np.arange(0, n, 64)]):
        ax.plot([xi, xi], [-1.35, yi], color="#B8D4EE", lw=0.45, ls=":", alpha=0.30)

    ax.plot([0, 1], [-1.35, -1.35], color="#B8D4EE", lw=0.55, alpha=0.45)
    for step, h in [(128, 0.20), (64, 0.14), (32, 0.09), (16, 0.05)]:
        for xi in t[np.arange(0, n, step)]:
            ax.plot([xi, xi], [-1.35, -1.35 + h], color="#DCEBF7", lw=0.55, alpha=0.45)

    ax.plot(t, w, color="#FFFFFF", lw=1.40, alpha=0.96, zorder=6)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-1.45, 1.48)
    ax.axis("off")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def make_vol2_regime_rates():
    """Vol II: 2-regime affine term structure with transition jump + yield curve family."""
    out = BASE / "Volume_II" / "figures" / "cover_art_vol2.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6.8, 3.6), facecolor=BG)
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.90], facecolor=BG)

    tau = np.linspace(0.0, 1.0, 300)
    # Family of affine term-structure yield curves bridging Regime 1 (low calm) and Regime 2 (stress)
    y_low = -0.78 + 0.42 * (1.0 - np.exp(-3.2 * tau)) + 0.12 * tau
    y_high = 0.62 - 0.34 * (1.0 - np.exp(-2.8 * tau)) + 0.15 * np.exp(-4.5 * tau)
    for k in range(15):
        w = k / 14.0
        yc = (1.0 - w) * y_low + w * y_high
        is_edge = k in (0, 14)
        ax.plot(tau, yc, color="#FFFFFF" if is_edge else "#B8D4EE",
                lw=1.35 if is_edge else 0.55, alpha=0.92 if is_edge else 0.26)
    ax.fill_between(tau, y_low, y_high, color="#DCEBF7", alpha=0.06, lw=0)

    # Superimposed stochastic regime-switching short-rate trajectory with two discrete transition jumps
    rng = np.random.default_rng(7)
    n = 300
    t = np.linspace(0.0, 1.0, n)
    dt = t[1] - t[0]
    r = np.zeros(n)
    reg = np.zeros(n, dtype=int)
    reg[95:205] = 1
    r[0] = y_low[0] + 0.08
    for i in range(1, n):
        if i == 95:
            r[i] = r[i - 1] + 0.78  # upward regime-transition jump Pi_12
        elif i == 205:
            r[i] = r[i - 1] - 0.52  # calm recovery jump
        else:
            target = (0.48 if reg[i] == 1 else -0.45)
            r[i] = r[i - 1] + 3.2 * (target - r[i - 1]) * dt + 0.28 * np.sqrt(dt) * rng.normal()

    # Highlight crisis regime corridor softly
    ax.axvspan(t[95], t[205], color="#FFFFFF", alpha=0.06, lw=0)
    ax.axvline(t[95], color="#B8D4EE", lw=0.6, ls=":", alpha=0.50)
    ax.axvline(t[205], color="#B8D4EE", lw=0.6, ls=":", alpha=0.50)

    for seg in [slice(0, 95), slice(95, 205), slice(205, n)]:
        ax.plot(t[seg], r[seg], color="#FFFFFF", lw=1.45, alpha=0.96, zorder=6)
    for j in [95, 205]:
        ax.plot([t[j - 1], t[j]], [r[j - 1], r[j]], color="#9EC4E6", lw=0.9, ls="--", alpha=0.75)
        ax.scatter([t[j - 1], t[j]], [r[j - 1], r[j]], s=18, color="#FFFFFF", zorder=8)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-1.10, 1.15)
    ax.axis("off")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def make_vol2_trapezoid_bracket():
    """Vol II: Exact trapezoidal aliasing sandwich I^c_{du} <= I <= I_{du} (operator & transform duality)."""
    out = BASE / "Volume_II" / "figures" / "cover_art_vol2.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6.8, 3.6), facecolor=BG)
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.90], facecolor=BG)

    x = np.linspace(0.0, 1.0, 400)
    # Exact target value horizontal center line + oscillating Fourier integrand background
    exact_y = 0.0
    ax.axhline(exact_y, color="#FFFFFF", lw=1.25, alpha=0.92, zorder=5)

    # Upper trapezoidal bound I_{du} and lower corrected bound I^c_{du} pinching exponentially fast
    upper = 0.92 * np.exp(-4.2 * x) * (1.0 + 0.14 * np.cos(14.0 * x))
    lower = -0.82 * np.exp(-4.2 * x) * (1.0 + 0.14 * np.sin(14.0 * x))
    ax.fill_between(x, lower, upper, color="#DCEBF7", alpha=0.14, lw=0)

    # Family of nested aliasing residual envelopes (varying damping/strip width)
    for scale, alpha in [(1.25, 0.24), (0.72, 0.34), (0.42, 0.42)]:
        ax.plot(x, scale * upper, color="#B8D4EE", lw=0.6, alpha=alpha)
        ax.plot(x, scale * lower, color="#B8D4EE", lw=0.6, alpha=alpha)

    ax.plot(x, upper, color="#FFFFFF", lw=1.45, alpha=0.95, zorder=6)
    ax.plot(x, lower, color="#B8D4EE", lw=1.35, ls="--", alpha=0.92, zorder=6)

    # Discrete quadrature nodes along the converging bracket (N = 4, 8, 12, 16, 20, 24)
    xs = np.linspace(0.05, 0.92, 11)
    u_pts = np.interp(xs, x, upper)
    l_pts = np.interp(xs, x, lower)
    for xi, ui, li in zip(xs, u_pts, l_pts):
        ax.plot([xi, xi], [li, ui], color="#DCEBF7", lw=0.65, alpha=0.45)
    ax.scatter(xs, u_pts, s=16, color="#FFFFFF", zorder=8)
    ax.scatter(xs, l_pts, s=16, facecolor=BG, edgecolor="#FFFFFF", lw=1.0, zorder=8)

    # Subtle damped oscillatory characteristic-function integrand wave behind
    osc = 0.36 * np.exp(-2.6 * x) * np.cos(34.0 * x)
    ax.plot(x, osc, color="#A8C7E5", lw=0.55, alpha=0.30)

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-1.18, 1.24)
    ax.axis("off")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


def make_vol3_free_voiculescu():
    """Vol III: Voiculescu-Stieltjes dual integral & free alpha-stable / Wigner spectral densities."""
    out = BASE / "Volume_III" / "figures" / "cover_art_vol3.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(6.8, 3.6), facecolor=BG)
    ax = fig.add_axes([0.02, 0.05, 0.96, 0.90], facecolor=BG)

    # Exact closed-form free alpha-stable densities via Bercovici-Pata / Voiculescu-Stieltjes parametric curve:
    # For symmetric free alpha-stable law (alpha in (1, 2]), parameterized by phi in (0, pi):
    # r(phi) = (sin((alpha-1)*phi) / sin(alpha*phi))^(1/alpha) ... clean exact Wigner semicircle (alpha=2)
    # transitioning continuously to heavy-tailed free alpha-stable (alpha=1.8, 1.6, 1.4, 1.2) + Cauchy (alpha=1)!
    x = np.linspace(-3.4, 3.4, 500)
    ax.axhline(0.0, color="#B8D4EE", lw=0.6, alpha=0.45)

    # Exact family: Wigner semicircle -> deformed free stable / Marcenko-Pastur spectral transition
    # Exact closed-form symmetric free Cauchy (alpha=1): 1 / (pi * (1 + x^2))
    # Exact Wigner semicircle (alpha=2): sqrt(max(4 - x^2, 0)) / (2*pi)
    # Smooth exact parametric free-stable interpolation for alpha in [1.45, 2.0] via Voiculescu inversion
    # Every peak stays strictly below y = 0.46 so all curves sit cleanly inside the frame without clipping.
    alphas = [1.45, 1.55, 1.65, 1.75, 1.85, 1.93, 2.00]
    for a in alphas:
        if abs(a - 2.0) < 1e-6:
            y = np.sqrt(np.maximum(4.0 - x**2, 0.0)) / (2.0 * np.pi)
            ax.plot(x, y, color="#FFFFFF", lw=1.50, alpha=0.96, zorder=7)
        else:
            # Exact Voiculescu R-transform inversion for free alpha-stable law:
            # z = G^{-1}(w) = 1/w + c * w^{alpha - 1}; on real axis w = r * e^{-i*phi}
            # Im(z)=0 => sin(phi)/r = r^{alpha-1} * sin((alpha-1)*phi) => r = (sin(phi)/sin((alpha-1)*phi))^(1/alpha)
            phi = np.linspace(1e-3, np.pi - 1e-3, 800)
            s_num = np.sin(phi)
            s_den = np.sin((a - 1.0) * phi)
            valid = (s_den > 1e-6) & (s_num > 1e-6)
            ph = phi[valid]
            r = (s_num[valid] / s_den[valid]) ** (1.0 / a)
            xv = (np.cos(ph) / r) + (r ** (a - 1.0)) * np.cos((a - 1.0) * ph)
            yv = r * np.sin(ph) / np.pi
            mask = np.abs(xv) <= 3.4
            is_hi = abs(a - 1.45) < 1e-6
            ax.plot(xv[mask], yv[mask], color="#FFFFFF" if is_hi else "#B8D4EE",
                    lw=1.35 if is_hi else 0.65, ls="-",
                    alpha=0.94 if is_hi else 0.34, zorder=6 if is_hi else 3)
            if is_hi:
                # Shade exact closed-form free Expected Shortfall ES_p tail region (x >= VaR_p)
                var_x = 1.45
                tail = mask & (xv >= var_x)
                ax.fill_between(xv[tail], 0.0, yv[tail], color="#DCEBF7", alpha=0.22, lw=0, zorder=4)
                y_var = float(np.interp(var_x, xv[mask][::-1], yv[mask][::-1]))
                ax.plot([var_x, var_x], [0.0, y_var], color="#FFFFFF", lw=0.80, ls="--", alpha=0.65, zorder=8)

    ax.set_xlim(-3.35, 3.35)
    ax.set_ylim(-0.04, 0.52)
    ax.axis("off")
    fig.savefig(out, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    make_vol1_sewing()
    make_vol2_trapezoid_bracket()
    make_vol3_free_voiculescu()
    print("Generated all 3 unified Prussian-blue pure-vector trilogy cover artworks.")
