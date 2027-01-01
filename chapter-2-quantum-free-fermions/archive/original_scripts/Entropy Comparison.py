import numpy as np
import numpy.linalg as LA
import matplotlib.pyplot as plt

# ======================================
# Parameters
# ======================================
N = 80
Nb = 4096
L = N + Nb
g = 0.5
lambda_ratio = 0.8
gc = lambda_ratio * g
R = 1.0 - lambda_ratio**2
T = lambda_ratio**2

t_min, t_max, nt = 1.0, 3000.0, 200
t_vals = np.linspace(t_min, t_max, nt)

# Momentum grid for hydro integrals
k_points = 4096
ks = np.linspace(-np.pi, np.pi, k_points, endpoint=False)
dk = (2*np.pi)/k_points
sin_k = np.sin(ks)

# ======================================
# Helper functions for Heaviside etc.
# ======================================
def Theta_strict(y):
    return (y > 0).astype(np.float64)  # Θ(0)=0

def max_s_needed(x, t, N):
    rough = int(np.ceil((abs(x) + t + 2*N) / (2*N)))
    return max(0, rough)

# ======================================
# n_t(x,k) for conformal defect (A1–A3)
# ======================================
def n_t_conformal(x, t, N, R, T):
    out = np.zeros_like(ks, dtype=float)
    Smax = max_s_needed(x, t, N)

    if x > 0:
        # (A1)
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += T * (R**s) * (w1 - w2)
    else:
        # (A2): x<0
        for s in range(Smax + 1):
            w1 = Theta_strict(-x - 2*s*N + t*sin_k)
            w2 = Theta_strict(-x - 2*s*N - 2*N + t*sin_k)
            out += (R**s) * (w1 - w2)
        # (A3): additional k<0 part
        for s in range(Smax + 1):
            w1 = Theta_strict(x - 2*s*N - t*sin_k)
            w2 = Theta_strict(x - 2*s*N - N - t*sin_k)
            out += (R**(s+1)) * (w1 - w2)
            w3 = Theta_strict(-x + 2*s*N + t*sin_k)
            w4 = Theta_strict(-x + 2*s*N - N + t*sin_k)
            out += (R**s) * (w3 - w4)
    np.clip(out, 0.0, 1.0, out=out)
    return out

# ======================================
# s_hydro(x,t): local Yang–Yang entropy density (Eq. 15)
# ======================================
def s_hydro(x, t, N, R, T):
    nt = n_t_conformal(x, t, N, R, T)
    # Avoid log(0)
    eps = 1e-12
    nt = np.clip(nt, eps, 1 - eps)
    integrand = -nt*np.log(nt) - (1 - nt)*np.log(1 - nt)
    return np.trapezoid(integrand, dx=dk) / (2*np.pi)

# ======================================
# Integrate s_hydro(x) to get total S^S_hydro and S^R_hydro (Eqs. 16,17)
# ======================================
def compute_S_hydro(N, R, T, t):
    x_left, x_right = -N - 50, 400
    xs = np.arange(x_left, x_right + 1)
    sh = np.array([s_hydro(x, t, N, R, T) for x in xs])
    S_sys = np.trapezoid(sh[(xs >= -N) & (xs <= 0)], xs[(xs >= -N) & (xs <= 0)])
    S_res = np.trapezoid(sh[xs > 0], xs[xs > 0])
    return S_sys, S_res

# ======================================
# Microscopic entanglement entropy (Eq. 10)
# ======================================
def build_h_conformal(N, Nb, g, gc):
    L = N + Nb
    h = np.zeros((L, L), dtype=complex)
    for i in range(L - 1):
        if i == N - 1:
            h[i, i + 1] = h[i + 1, i] = -gc
        else:
            h[i, i + 1] = h[i + 1, i] = -g
    # on-site energies for conformal defect
    onsite = np.sqrt(max(g*g - gc*gc, 0.0))
    h[N-1, N-1] = onsite
    h[N, N]     = -onsite
    return h

def compute_S_exact(N, Nb, g, gc, t_vals):
    L = N + Nb
    h = build_h_conformal(N, Nb, g, gc)
    eps, U = LA.eigh(h)
    U_S = U[:N, :]
    C0 = np.zeros((L, L), dtype=complex)
    C0[:N, :N] = np.eye(N)
    C0_e = U.conj().T @ C0 @ U
    S_exact = []
    for t in t_vals:
        phase = np.exp(1j * eps * t)
        Ct_e = C0_e * np.outer(phase, phase.conj())
        Cs = U_S @ Ct_e @ U_S.conj().T
        vals = np.clip(np.real(LA.eigvalsh(Cs)), 1e-12, 1-1e-12)
        S_exact.append(-np.sum((1-vals)*np.log(1-vals) + vals*np.log(vals)))
    return np.array(S_exact)

# ======================================
# Compute all three entropies vs time
# ======================================
S_sys_hydro, S_res_hydro = [], []
for t in t_vals:
    Ss, Sr = compute_S_hydro(N, R, T, t)
    S_sys_hydro.append(Ss)
    S_res_hydro.append(Sr)

S_sys_hydro = np.array(S_sys_hydro)
S_res_hydro = np.array(S_res_hydro)
S_exact = compute_S_exact(N, Nb, g, gc, t_vals)

# ======================================
# Plot all three
# ======================================
plt.figure(figsize=(8,5.2))
plt.plot(t_vals, S_exact, 'k-', lw=2, label=r'Exact $S(t)$ [Eq. (10)]')
plt.plot(t_vals, S_sys_hydro, 'C0--', lw=2, label=r'$S^{(S)}_{\mathrm{hydro}}(t)$ [Eq. (16)]')
plt.plot(t_vals, S_res_hydro, 'C1--', lw=2, label=r'$S^{(R)}_{\mathrm{hydro}}(t)$ [Eq. (17)]')
plt.axvline(2*N, ls=':', color='gray', lw=1.2, label=r'$t_P = 2N$')

plt.xlabel('Time $t$')
plt.ylabel('Entropy $S(t)$')
plt.title('Comparison: Exact vs Hydrodynamic Entropies — Conformal Defect')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
