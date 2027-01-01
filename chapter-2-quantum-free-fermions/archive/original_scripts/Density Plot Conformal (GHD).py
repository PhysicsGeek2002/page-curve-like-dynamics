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
# Hydrodynamic density (conformal defect) with safe guards
# ρ(x,t) = ∫ dk/(2π) n_t(x,k); (A1)-(A3); R=1-λ^2, T=λ^2
# -----------------------------------

g = 0.5
lambda_ratio = 0.8
R = 1.0 - lambda_ratio**2
T = lambda_ratio**2
N = 80

times = [40.0, 80.0, 120.0, 160.0, 200.0, 300.0]

# Plot window
x_left, x_right = -N - 20, 400
xs = np.arange(x_left, x_right + 1)

# k-grid
k_points = 4096
ks = np.linspace(-np.pi, np.pi, k_points, endpoint=False)
dk = (2*np.pi)/k_points
sin_k = np.sin(ks)

def Theta_strict(y):
    # Strict Heaviside: Θ(y) = 1 if y>0 else 0; Θ(0)=0 to avoid double counting boundaries
    return (y > 0).astype(np.float64)

def max_s_needed(x, t, N):
    """
    Quick adaptive cutoff for image index s.
    Windows involve shifts by 2sN; once 2sN >> |x| + t + 2N, further terms vanish.
    """
    if N <= 0:
        return 0
    rough = int(np.ceil((abs(x) + t + 2*N) / (2*N)))
    return max(0, rough)

def n_t_conformal(x, t, N, R, T):
    """
    Compute n_t(x,k) on the ks grid using (A1)-(A3).
    Applies clipping to [0,1] to remove numerical over-count from window overlaps.
    """
    out = np.zeros_like(ks, dtype=np.float64)
    Smax = max_s_needed(x, t, N)

    if x > 0:
        # (A1)
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += T * (R**s) * (w1 - w2)
    else:
        # (A2) first part: k>0 branch captured by windows
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += (R**s) * (w1 - w2)
        # (A3) k<0 terms
        for s in range(Smax + 1):
            w1 = Theta_strict(x - 2*s*N - t*sin_k)
            w2 = Theta_strict(x - 2*s*N - N - t*sin_k)
            out += (R**(s+1)) * (w1 - w2)
            w3 = Theta_strict(-x + 2*s*N + t*sin_k)
            w4 = Theta_strict(-x + 2*s*N - N + t*sin_k)
            out += (R**s) * (w3 - w4)

    # Clip to physical range to guard against tiny numerical overshoots
    np.clip(out, 0.0, 1.0, out=out)
    return out

def rho_hydro(xs, t, N, R, T):
    rhos = np.empty_like(xs, dtype=np.float64)
    for i, x in enumerate(xs):
        nt = n_t_conformal(x, t, N, R, T)
        rhos[i] = np.trapezoid(nt, dx=dk) / (2*np.pi)
    # Final safety clip (should be unnecessary after nt clipping, but harmless)
    np.clip(rhos, 0.0, 1.0, out=rhos)
    return rhos

# --------- Plot ----------
plt.figure(figsize=(6, 4))
for t in times:
    rho = rho_hydro(xs, t, N, R, T)
    plt.plot(xs, rho, label=f"t = {t:g}", lw=2)

plt.axvline(0, ls="--", lw=0.8)

plt.xlim(x_left, x_right)
plt.ylim(-0.05, 1.05)

plt.xlabel(r"Position $x$")
plt.ylabel(r"$\rho_{\mathrm{hydro}}(x,t)$")

plt.legend(ncol=2, frameon=False)

plt.tick_params(direction="in", top=True, right=True)

plt.tight_layout()

plt.savefig("hydro_density_conformal.pdf", bbox_inches="tight")

plt.show()
plt.close()