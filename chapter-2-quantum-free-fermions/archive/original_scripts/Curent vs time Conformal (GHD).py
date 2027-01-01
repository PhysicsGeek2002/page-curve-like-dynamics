import numpy as np
import matplotlib.pyplot as plt

# -----------------------------------
# Hydrodynamic density (conformal defect) with safeguards
# -----------------------------------
g = 0.5
lambda_ratio = 0.8
R = 1.0 - lambda_ratio**2
T = lambda_ratio**2
N = 80

# Time grid for I(t): dense so derivative is smooth
t_min, t_max = 1, 2000.0
num_t = 1000
times = np.linspace(t_min, t_max, num_t)

# x-window: only need the system region [-N,0] for N_sys(t)
# (we add a small buffer for stability of image sums)
x_left, x_right = -N - 20, 2000
xs = np.arange(x_left, x_right + 1)

# k-grid
k_points = 4096
ks = np.linspace(-np.pi, np.pi, k_points, endpoint=False)
dk = (2*np.pi)/k_points
sin_k = np.sin(ks)

def Theta_strict(y):  # Θ(0)=0
    return (y > 0).astype(np.float64)

def max_s_needed(x, t, N):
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

# ---- Compute N_sys(t) on dense grid ----
mask_sys = (xs >= -N) & (xs <= 0)
xs_sys = xs[mask_sys]
Ns_t = np.empty_like(times, dtype=np.float64)

for it, t in enumerate(times):
    rho = rho_hydro(xs, t, N, R, T)
    Ns_t[it] = np.trapezoid(rho[mask_sys], xs_sys)

# ---- Current I(t) = -dN_sys/dt via finite differences ----
dt = times[1] - times[0]
I_t = np.empty_like(Ns_t)

# central differences for interior
I_t[1:-1] = -(Ns_t[2:] - Ns_t[:-2]) / (2*dt)
# forward/backward for ends
I_t[0]  = -(Ns_t[1] - Ns_t[0]) / dt
I_t[-1] = -(Ns_t[-1] - Ns_t[-2]) / dt

# ---- Plot I(t) ----
plt.figure(figsize=(7, 4))
plt.plot(times, I_t, lw=2)
plt.xlabel("Time t")
plt.ylabel(r"Current $I(t) = -\frac{dN_{\mathrm{sys}}}{dt}$")
plt.title(f"Hydrodynamic current $I(t)$ — Conformal defect (λ={lambda_ratio:.2f})")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
