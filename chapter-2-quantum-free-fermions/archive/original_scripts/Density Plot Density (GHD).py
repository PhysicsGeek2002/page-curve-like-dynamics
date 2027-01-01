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
# -----------------------------------
# Hydrodynamic density (density defect)
# ρ(x,t) = ∫_{-π}^{π} dk/(2π) n_t(x,k)
# using (A1)–(A3) with k-dependent R_k (density defect), T_k = 1 - R_k
# -----------------------------------

# Parameters
g = 0.5
lambda_ratio = 0.8                  # λ = g_c / g
N = 80                               # initially filled block [-N+1..0]
times = [40.0, 80.0, 120.0, 160.0, 200.0, 300.0]

# Plot window near the junction
x_left, x_right = -N - 20, 400
xs = np.arange(x_left, x_right + 1)

# k-grid
k_points = 4096
ks = np.linspace(-np.pi, np.pi, k_points, endpoint=False)
dk = (2*np.pi)/k_points
sin_k = np.sin(ks)
cos_k = np.cos(ks)

def Theta_strict(y):
    # Θ(0)=0 to avoid boundary double counting
    return (y > 0).astype(np.float64)

# --- Density defect reflection R_k (given in your model text) ---
# R_k = [ λ^2 (λ - 2 cos k)^2 ] / [ 2 + 2 λ^2 + λ^4 - 4 λ^3 cos k + 2(λ^2 - 1) cos 2k ]
def R_k_density(k, lam):
    lam2 = lam * lam
    num = lam2 * (lam - 2.0*np.cos(k))**2
    den = 2.0 + 2.0*lam2 + lam2*lam2 - 4.0*(lam2*lam)*np.cos(k) + 2.0*(lam2 - 1.0)*np.cos(2.0*k)
    return num / den

def max_s_needed(x, t, N):
    # adaptive cutoff for image index s
    if N <= 0:
        return 0
    rough = int(np.ceil((abs(x) + t + 2*N) / (2*N)))
    return max(0, rough)

def n_t_density(x, t, N, lam):
    """
    n_t(x,k) for density defect on the ks grid.
    Uses (A1)-(A3) with R(k) from R_k_density and T(k)=1-R(k).
    """
    Rk = R_k_density(ks, lam)
    Tk = 1.0 - Rk

    out = np.zeros_like(ks, dtype=np.float64)
    Smax = max_s_needed(x, t, N)

    if x > 0:
        # (A1): x>0
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += Tk * (Rk**s) * (w1 - w2)
    else:
        # (A2): k>0 branch captured by windows
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += (Rk**s) * (w1 - w2)
        # (A3): k<0 branches
        for s in range(Smax + 1):
            # term with R^{s+1}
            w1 = Theta_strict(x - 2*s*N - t*sin_k)
            w2 = Theta_strict(x - 2*s*N - N - t*sin_k)
            out += (Rk**(s+1)) * (w1 - w2)
            # term with R^{s}
            w3 = Theta_strict(-x + 2*s*N + t*sin_k)
            w4 = Theta_strict(-x + 2*s*N - N + t*sin_k)
            out += (Rk**s) * (w3 - w4)

    # Clip to [0,1] to guard against tiny numerical over/undershoots
    np.clip(out, 0.0, 1.0, out=out)
    return out

def rho_hydro_density(xs, t, N, lam):
    rhos = np.empty_like(xs, dtype=np.float64)
    for i, x in enumerate(xs):
        ntk = n_t_density(x, t, N, lam)
        rhos[i] = np.trapezoid(ntk, dx=dk) / (2*np.pi)
    np.clip(rhos, 0.0, 1.0, out=rhos)
    return rhos

# --------- Plot ----------
plt.figure(figsize=(6,4))

for t in times:
    rho = rho_hydro_density(xs, t, N, lambda_ratio)
    plt.plot(xs, rho, label=f"t = {t:g}")

plt.axvline(0, ls="--", lw=0.8)

plt.xlim(x_left, x_right)
plt.ylim(-0.05, 1.05)

plt.xlabel(r"Position $x$")
plt.ylabel(r"$\rho(x,t)$")

plt.legend(ncol=2, frameon=False)
plt.tick_params(direction="in", top=True, right=True)

plt.tight_layout()

plt.savefig("Density_Plot_DensityDefect_Hydro.pdf", bbox_inches="tight")

plt.show()
plt.close()
