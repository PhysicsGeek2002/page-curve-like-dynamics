import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------
# Hydrodynamic N_sys(t) for conformal defect over a dense time grid
# -----------------------------------

g = 0.5
lambda_ratio = 0.8
R = 1.0 - lambda_ratio**2
T = lambda_ratio**2
N = 80

# Dense time grid (continuum-like)
t_min, t_max = 0.0, 3000.0
num_t = 6000                 # e.g., one point per 0.5 time units
times_dense = np.linspace(t_min, t_max, num_t)

# Spatial window (keep small for speed; only system region matters for N_sys)
x_left, x_right = -N - 20, 500
xs = np.arange(x_left, x_right + 1)

# k-grid
k_points = 4096
ks = np.linspace(-np.pi, np.pi, k_points, endpoint=False)
dk = (2*np.pi)/k_points
sin_k = np.sin(ks)

def Theta_strict(y):
    return (y > 0).astype(np.float64)  # Θ(0)=0

def max_s_needed(x, t, N):
    if N <= 0:
        return 0
    rough = int(np.ceil((abs(x) + t + 2*N) / (2*N)))
    return max(0, rough)

def n_t_conformal(x, t, N, R, T):
    out = np.zeros_like(ks, dtype=np.float64)
    Smax = max_s_needed(x, t, N)

    if x > 0:
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += T * (R**s) * (w1 - w2)
    else:
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += (R**s) * (w1 - w2)
        for s in range(Smax + 1):
            w1 = Theta_strict(x - 2*s*N - t*sin_k)
            w2 = Theta_strict(x - 2*s*N - N - t*sin_k)
            out += (R**(s+1)) * (w1 - w2)
            w3 = Theta_strict(-x + 2*s*N + t*sin_k)
            w4 = Theta_strict(-x + 2*s*N - N + t*sin_k)
            out += (R**s) * (w3 - w4)

    np.clip(out, 0.0, 1.0, out=out)
    return out

def rho_hydro(xs, t, N, R, T):
    rhos = np.empty_like(xs, dtype=np.float64)
    for i, x in enumerate(xs):
        nt = n_t_conformal(x, t, N, R, T)
        rhos[i] = np.trapezoid(nt, dx=dk) / (2*np.pi)
    np.clip(rhos, 0.0, 1.0, out=rhos)
    return rhos

# --- Compute N_sys(t) on dense time grid ---
mask_sys = (xs >= -N) & (xs <= 0)
Ns_t = np.empty_like(times_dense, dtype=np.float64)

for it, t in enumerate(times_dense):
    rho = rho_hydro(xs, t, N, R, T)
    Ns_t[it] = np.trapezoid(rho[mask_sys], xs[mask_sys])

# --- Plot N(t) vs t ---
plt.figure(figsize=(7, 4))
plt.plot(times_dense, Ns_t, lw=2)
plt.xlabel("Time t")
plt.ylabel(r"Total particle number in system $N_{\mathrm{sys}}(t)$")
plt.title(f"Hydrodynamic $N_{{sys}}(t)$ — Conformal defect (λ={lambda_ratio:.2f})")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
