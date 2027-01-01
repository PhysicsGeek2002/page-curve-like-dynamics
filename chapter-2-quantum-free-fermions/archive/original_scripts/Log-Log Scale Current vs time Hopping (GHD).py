import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------
# Hydrodynamic current I(t) — HOPPING defect via flux at the junction
# I(t) = J(0,t) = ∫ dk/(2π) v(k) n_t(x=0,k)
# - No time derivative → very flat early-time plateau
# - Three system sizes N = 50, 100, 150
# - Page times t_P = 2N; t^{-3/2} overlay
# -----------------------------------

g = 0.5
lambda_ratio = 0.8                  # λ = g_c / g
Ns = [50, 100, 150]

# Time grid (avoid t=0 on log axis)
t_min, t_max = 1.0, 3000.0
num_t = 2401
times = np.linspace(t_min, t_max, num_t)

# k-grid
k_points = 8192                     # dense k helps smooth flux
ks = np.linspace(-np.pi, np.pi, k_points, endpoint=False)
dk = (2*np.pi)/k_points
sin_k = np.sin(ks)

def Theta_strict(y):
    return (y > 0).astype(np.float64)  # Θ(0)=0

def max_s_needed(x, t, N):
    # modest safety margin; increase +3*N if you ever see late-time chatter
    rough = int(np.ceil((abs(x) + t + 2*N) / (2*N)))
    return max(0, rough)

# ---- R_k for hopping defect ----
# R_k = (λ^2 − 1)^2 / (λ^4 + 1 − 2 λ^2 cos(2k))
def R_k_hopping(k, lam):
    lam2 = lam*lam
    num = (lam2 - 1.0)**2
    den = lam2*lam2 + 1.0 - 2.0*lam2*np.cos(2.0*k)
    return num / den

def n_t_hopping(x, t, N, lam):
    """n_t(x,k) using (A1)-(A3) for the hopping defect on ks grid."""
    Rk = R_k_hopping(ks, lam)
    Tk = 1.0 - Rk

    out = np.zeros_like(ks, dtype=np.float64)
    Smax = max_s_needed(x, t, N)

    if x > 0:
        # (A1)
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += Tk * (Rk**s) * (w1 - w2)
    else:
        # (A2)
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += (Rk**s) * (w1 - w2)
        # (A3)
        for s in range(Smax + 1):
            w1 = Theta_strict(x - 2*s*N - t*sin_k)
            w2 = Theta_strict(x - 2*s*N - N - t*sin_k)
            out += (Rk**(s+1)) * (w1 - w2)
            w3 = Theta_strict(-x + 2*s*N + t*sin_k)
            w4 = Theta_strict(-x + 2*s*N - N + t*sin_k)
            out += (Rk**s) * (w3 - w4)

    np.clip(out, 0.0, 1.0, out=out)
    return out

# ---------- Current via flux at the junction (no d/dt) ----------
# Continuity: I(t) = J(0,t) - J(-N,t). Left wall perfectly reflecting ⇒ J(-N,t)=0.
# v(k) = dε/dk = 2 g sin k = sin k (since g = 1/2)
def current_flux_hopping(t, N, lam):
    x = 0
    nt0 = n_t_hopping(x, t, N, lam)   # n_t at x=0 on the k-grid
    v = sin_k
    I = np.trapezoid(v * nt0, dx=dk) / (2*np.pi)
    return I

def compute_current_hopping_by_flux(N, times, lam):
    It = np.empty_like(times, dtype=float)
    for i, t in enumerate(times):
        It[i] = current_flux_hopping(t, N, lam)
    # mask non-positive for log plotting (rare; keeps plot clean)
    It = np.where(It > 0, It, np.nan)
    return It

# ---- Compute and plot ----
plt.figure(figsize=(8, 5.2))
colors = ["C0", "C1", "C2"]
p_exp = 1.5   # hopping defect decay exponent 3/2

for c, Nval in zip(colors, Ns):
    I = compute_current_hopping_by_flux(Nval, times, lambda_ratio)
    plt.plot(times, I, lw=2, color=c, label=f"N={Nval}")

    # Page time t_P = 2N
    tP = 2.0 * Nval
    plt.axvline(tP, color=c, ls=":", lw=1.5, alpha=0.9)

    # t^{-3/2} reference (start at 1.2 t_P, normalize there)
    t_star = 1.2 * tP
    idx_star = np.nanargmin(np.abs(times - t_star))
    if not np.isnan(I[idx_star]):
        I_star = I[idx_star]
        ref = np.full_like(times, np.nan)
        m = times >= t_star
        ref[m] = I_star * (times[m] / t_star)**(-p_exp)
        plt.plot(times, ref, ls="--", color=c, alpha=0.9)

plt.xscale("log"); plt.yscale("log")
plt.xlim(t_min, t_max)
plt.ylim(1e-3, 2.0)  # adjust if needed

plt.xlabel("Time $t$ (log scale)")
plt.ylabel(r"Current $I(t)$ (log scale)")
plt.title(r"Current $I(t)$ — Hopping defect via flux ($\propto t^{-3/2}$ after $t_P=2N$)")
plt.legend(title="System size", loc="upper right")
plt.grid(True, which="both", ls=":", alpha=0.35)
plt.tight_layout()
plt.show()
