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
# Hydrodynamic current I(t) for DENSITY defect (x-loop version; shows early plateau)
# I(t) = -d/dt ∫_{-N}^0 ρ(x,t) dx
# Three system sizes N = 50, 100, 150
# Page times t_P = 2N; t^{-4/3} guide
# -----------------------------------

g = 0.5
lambda_ratio = 0.8
Ns = [50, 100, 150]
t_min, t_max = 1.0, 3000.0
num_t = 2001
times = np.linspace(t_min, t_max, num_t)

# k-grid
k_points = 4096
ks = np.linspace(-np.pi, np.pi, k_points, endpoint=False)
dk = (2*np.pi)/k_points
sin_k = np.sin(ks)

def Theta_strict(y):
    return (y > 0).astype(np.float64)  # Θ(0)=0

def max_s_needed(x, t, N):
    # modest safety margin; increase +3*N if you see tiny late-time chatter
    rough = int(np.ceil((abs(x) + t + 2*N) / (2*N)))
    return max(0, rough)

# ---- R_k for density defect ----
# R_k = [ λ^2 (λ - 2 cos k)^2 ] / [ 2 + 2 λ^2 + λ^4 - 4 λ^3 cos k + 2(λ^2 - 1) cos 2k ]
def R_k_density(k, lam):
    lam2 = lam*lam
    num = lam2 * (lam - 2.0*np.cos(k))**2
    den = 2.0 + 2.0*lam2 + lam2*lam2 - 4.0*(lam2*lam)*np.cos(k) + 2.0*(lam2 - 1.0)*np.cos(2.0*k)
    return num / den

def n_t_density(x, t, N, lam):
    """n_t(x,k) using (A1)-(A3) for the density defect on ks grid."""
    Rk = R_k_density(ks, lam)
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

def rho_hydro(xs, t, N, lam):
    rhos = np.empty_like(xs, dtype=np.float64)
    for i, x in enumerate(xs):
        nt = n_t_density(x, t, N, lam)
        rhos[i] = np.trapezoid(nt, dx=dk) / (2*np.pi)
    np.clip(rhos, 0.0, 1.0, out=rhos)
    return rhos

def current_density(N, times, lam):
    # x-grid: only system region [-N,0] with a small buffer
    x_left, x_right = -N - 20, 10
    xs = np.arange(x_left, x_right + 1)
    mask_sys = (xs >= -N) & (xs <= 0)
    xs_sys = xs[mask_sys]

    # N_sys(t)
    Ns_t = np.empty_like(times, dtype=np.float64)
    for it, t in enumerate(times):
        rho = rho_hydro(xs, t, N, lam)
        Ns_t[it] = np.trapezoid(rho[mask_sys], xs_sys)

    # I(t) = -dN/dt (central differences)
    dt = times[1] - times[0]
    I = np.empty_like(Ns_t)
    I[1:-1] = -(Ns_t[2:] - Ns_t[:-2]) / (2*dt)
    I[0]    = -(Ns_t[1] - Ns_t[0])   / dt
    I[-1]   = -(Ns_t[-1] - Ns_t[-2]) / dt
    # Optional: mask non-positive for log plot; comment out if you want to see tiny early values
    I = np.where(I > 0, I, np.nan)
    return I

# ---- Compute and plot ----
plt.figure(figsize=(6,4))
colors = ["C0", "C1", "C2"]
p_exp = 4.0/3.0

for c, Nval in zip(colors, Ns):
    I = current_density(Nval, times, lambda_ratio)
    plt.plot(times, I, color=c, label=rf"$N={Nval}$")

    # Page time t_P = 2N
    tP = 2.0 * Nval
    plt.axvline(tP, color=c, ls=":", lw=1.5)

    # t^{-4/3} guide
    t_star = 1.2 * tP
    idx_star = np.nanargmin(np.abs(times - t_star))
    if not np.isnan(I[idx_star]):
        I_star = I[idx_star]
        ref = np.full_like(times, np.nan)
        m = times >= t_star
        ref[m] = I_star * (times[m] / t_star)**(-p_exp)
        plt.plot(times, ref, ls="--", color=c)

plt.xscale("log")
plt.yscale("log")

plt.xlim(t_min, t_max)
plt.ylim(1e-3, 2.0)

plt.xlabel(r"$t$")
plt.ylabel(r"$I(t)$")

plt.legend(frameon=False)
plt.tick_params(direction="in", top=True, right=True)

plt.tight_layout()

plt.savefig("Current_DensityDefect_Hydro.pdf", bbox_inches="tight")

plt.show()
plt.close()