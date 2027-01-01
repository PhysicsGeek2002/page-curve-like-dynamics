import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 14,
    "axes.labelsize": 16,
    "legend.fontsize": 13,
    "lines.linewidth": 2.5
})
# ========= Setup (conformal defect; flux-based current) =========
g = 0.5
lambda_ratio = 0.8
R = 1.0 - lambda_ratio**2      # k-independent (conformal)
T = lambda_ratio**2
Ns = [50, 100, 150]

# Time grid (avoid t=0 on log axis)
t_min, t_max = 1.0, 3000.0
num_t = 2401                    # Δt ~ 1.25
times = np.linspace(t_min, t_max, num_t)

# k-grid (smooth integrals)
k_points = 8192
ks = np.linspace(-np.pi, np.pi, k_points, endpoint=False)
dk = (2*np.pi)/k_points
sin_k = np.sin(ks)

def Theta_strict(y):
    return (y > 0).astype(np.float64)  # Θ(0)=0

def max_s_needed(x, t, N):
    # modest safety margin
    rough = int(np.ceil((abs(x) + t + 3*N) / (2*N)))
    return max(0, rough)

def n_t_conformal(x, t, N, R, T):
    """ n_t(x,k) via (A1)-(A3) on ks grid (conformal, R,T constants). """
    out = np.zeros_like(ks, dtype=np.float64)
    Smax = max_s_needed(x, t, N)

    if x > 0:
        # (A1)
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += T * (R**s) * (w1 - w2)
    else:
        # (A2)
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += (R**s) * (w1 - w2)
        # (A3)
        for s in range(Smax + 1):
            w1 = Theta_strict(x - 2*s*N - t*sin_k)
            w2 = Theta_strict(x - 2*s*N - N - t*sin_k)
            out += (R**(s+1)) * (w1 - w2)
            w3 = Theta_strict(-x + 2*s*N + t*sin_k)
            w4 = Theta_strict(-x + 2*s*N - N + t*sin_k)
            out += (R**s) * (w3 - w4)

    np.clip(out, 0.0, 1.0, out=out)
    return out

# ---------- Current via flux at the junction (no time derivative) ----------
# Continuity: I(t) = J(0,t) - J(-N,t). Left wall perfectly reflecting ⇒ J(-N,t)=0.
# v(k) = dε/dk = 2 g sin k = sin k (since g = 1/2)
def current_flux_conformal(t, N, R, T):
    x = 0
    nt0 = n_t_conformal(x, t, N, R, T)   # n_t at x=0 on the k-grid
    v = sin_k                             # group velocity at g=0.5
    I = np.trapezoid(v * nt0, dx=dk) / (2*np.pi)
    return I

def compute_current_conformal_by_flux(N, times):
    It = np.empty_like(times, dtype=float)
    for i, t in enumerate(times):
        It[i] = current_flux_conformal(t, N, R, T)
    # Mask non-positive for log plotting (optional)
    It = np.where(It > 0, It, np.nan)
    return It

# ---------- Compute and plot ----------
plt.figure(figsize=(6,4))
colors = ["C0", "C1", "C2"]

for c, Nval in zip(colors, Ns):
    I = compute_current_conformal_by_flux(Nval, times)
    plt.plot(times, I, color=c, label=rf"$N={Nval}$")

    # Page time t_P = 2N
    tP = 2.0 * Nval
    plt.axvline(tP, color=c, ls=":", lw=1.5)

    # t^{-2} reference
    t_star = 1.2 * tP
    idx_star = np.nanargmin(np.abs(times - t_star))
    if not np.isnan(I[idx_star]):
        I_star = I[idx_star]
        ref = np.full_like(times, np.nan)
        mask = times >= t_star
        ref[mask] = I_star * (times[mask] / t_star)**(-2.0)
        plt.plot(times, ref, ls="--", color=c)

# Log–log axes
plt.xscale("log")
plt.yscale("log")

plt.xlim(t_min, t_max)
plt.ylim(1e-3, 2.0)

plt.xlabel(r"$t$")
plt.ylabel(r"$I(t)$")

plt.legend(frameon=False)
plt.tick_params(direction="in", top=True, right=True)

plt.tight_layout()

plt.savefig("Current_Conformal_Flux_GHD.pdf", bbox_inches="tight")

plt.show()
plt.close()