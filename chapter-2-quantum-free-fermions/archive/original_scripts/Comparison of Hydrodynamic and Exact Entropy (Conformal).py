import numpy as np
import numpy.linalg as LA
import matplotlib.pyplot as plt

# ===========================
# Parameters (conformal defect)
# ===========================
N  = 80
Nb = 4096
L  = N + Nb
g  = 0.5
lam = 0.8
gc  = lam * g
R   = 1.0 - lam**2
T   = lam**2
tP  = 2 * N

# Time grid (longer range, fine sampling)
t_vals = np.linspace(0, 1020, 160)  # linear time grid for smooth long-time view

# k-grid for hydrodynamics
k_points = 4096
ks = np.linspace(-np.pi, np.pi, k_points, endpoint=False)
dk = (2*np.pi)/k_points
sin_k = np.sin(ks)

# ===========================
# Helper functions
# ===========================
def Theta(y):
    return (y > 0).astype(float)

def max_s_needed(x, t, N):
    return max(0, int(np.ceil((abs(x) + t + 2*N) / (2*N))))

def n_t_conformal(x, t, N, R, T):
    out = np.zeros_like(ks)
    Smax = max_s_needed(x, t, N)
    if x > 0:
        for s in range(Smax + 1):
            out += T * (R**s) * (Theta(-x - 2*s*N + t*sin_k) - Theta(-x - 2*s*N - 2*N + t*sin_k))
    else:
        for s in range(Smax + 1):
            out += (R**s) * (Theta(-x - 2*s*N + t*sin_k) - Theta(-x - 2*s*N - 2*N + t*sin_k))
        for s in range(Smax + 1):
            out += (R**(s+1)) * (Theta(x - 2*s*N - t*sin_k) - Theta(x - 2*s*N - N - t*sin_k))
            out += (R**s) * (Theta(-x + 2*s*N + t*sin_k) - Theta(-x + 2*s*N - N + t*sin_k))
    np.clip(out, 0.0, 1.0, out=out)
    return out

def s_hydro(x, t, N, R, T):
    nt = n_t_conformal(x, t, N, R, T)
    nt = np.clip(nt, 1e-12, 1-1e-12)
    integrand = -nt*np.log(nt) - (1-nt)*np.log(1-nt)
    return np.trapezoid(integrand, dx=dk) / (2*np.pi)

def S_hydro_sys_res(t, N, R, T):
    x_left, x_right = -N-40, int(min(t + 100, 1000))
    xs = np.arange(x_left, x_right+1, 1)
    sh = np.array([s_hydro(x, t, N, R, T) for x in xs])
    S_sys = np.trapezoid(sh[(xs >= -N) & (xs <= 0)], xs[(xs >= -N) & (xs <= 0)])
    S_res = np.trapezoid(sh[xs > 0], xs[xs > 0])
    return S_sys, S_res

def build_h_conformal(N, Nb, g, gc):
    L = N + Nb
    h = np.zeros((L, L), dtype=np.complex128)
    for i in range(L - 1):
        h[i, i+1] = h[i+1, i] = -g
    h[N-1, N] = h[N, N-1] = -gc
    onsite = np.sqrt(max(g*g - gc*gc, 0.0))
    h[N-1, N-1] =  onsite
    h[N,   N]   = -onsite
    return h

def S_exact_vs_t(N, Nb, g, gc, t_array):
    L = N + Nb
    h = build_h_conformal(N, Nb, g, gc)
    eps, U = LA.eigh(h)
    U_S = U[:N, :]
    C0 = np.zeros((L, L), dtype=np.complex128)
    C0[:N, :N] = np.eye(N)
    C0_e = U.conj().T @ C0 @ U
    S_exact = np.zeros_like(t_array)
    for j, t in enumerate(t_array):
        phase = np.exp(1j * eps * t)
        Ct_e = C0_e * np.outer(phase, phase.conj())
        Cs = U_S @ Ct_e @ U_S.conj().T
        eigs = np.clip(LA.eigvalsh(Cs).real, 1e-12, 1-1e-12)
        S_exact[j] = -np.sum((1-eigs)*np.log(1-eigs) + eigs*np.log(eigs))
    return S_exact

# ===========================
# Compute all entropies
# ===========================
print("Computing exact and hydrodynamic entropies...")
S_exact = S_exact_vs_t(N, Nb, g, gc, t_vals)
S_sys, S_res = [], []
for t in t_vals:
    Ss, Sr = S_hydro_sys_res(t, N, R, T)
    S_sys.append(Ss)
    S_res.append(Sr)
S_sys = np.array(S_sys)
S_res = np.array(S_res)

# ===========================
# Plot — linear scale (clean)
# ===========================
plt.figure(figsize=(7.5, 4.8))
plt.plot(t_vals, S_sys, color='orange', lw=2.2, label=r'System $S^{(S)}_{\rm hydro}(t)$')
plt.plot(t_vals, S_res, color='green', lw=2.2, label=r'Reservoir $S^{(R)}_{\rm hydro}(t)$')
plt.plot(t_vals, S_exact, color='blue', lw=2.2, label=r'Exact $S(t)$')

plt.xlabel('Time t')
plt.ylabel('Entropy')
plt.title('Comparison of Hydrodynamic and Exact Entropy (Conformal Defect)')
plt.legend(frameon=True)
plt.grid(True, alpha=0.35)
plt.tight_layout()
plt.show()

