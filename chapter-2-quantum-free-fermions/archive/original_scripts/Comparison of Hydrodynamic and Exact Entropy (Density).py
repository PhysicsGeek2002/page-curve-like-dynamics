import numpy as np
import numpy.linalg as LA
import matplotlib.pyplot as plt

# ===========================
# Parameters (density defect)
# ===========================
N  = 80
Nb = 4096
L  = N + Nb
g  = 0.5
lam = 0.8
gc  = lam * g
tP  = 2 * N

# Time grid
t_vals = np.linspace(0, 1020, 160)

# k-grid for hydrodynamics
k_points = 4096
ks = np.linspace(-np.pi, np.pi, k_points, endpoint=False)
dk = (2*np.pi)/k_points
sin_k = np.sin(ks)

def Theta(y): return (y > 0).astype(float)
def max_s_needed(x, t, N): return max(0, int(np.ceil((abs(x) + t + 2*N) / (2*N))))

# --- R(k), T(k) for density defect ---
# R_k = [ λ^2 (λ - 2 cos k)^2 ] / [ 2 + 2λ^2 + λ^4 - 4λ^3 cos k + 2(λ^2 - 1) cos 2k ],  T_k = 1 - R_k
lam2 = lam**2; lam3 = lam**3; lam4 = lam**4
num = lam2 * (lam - 2.0*np.cos(ks))**2
den = 2.0 + 2.0*lam2 + lam4 - 4.0*lam3*np.cos(ks) + 2.0*(lam2 - 1.0)*np.cos(2.0*ks)
Rk = num / den
Tk = 1.0 - Rk

def n_t_density(x, t, N):
    out = np.zeros_like(ks)
    Smax = max_s_needed(x, t, N)

    if x > 0:
        for s in range(Smax + 1):
            out += Tk * (Rk**s) * (Theta(-x - 2*s*N + t*sin_k) - Theta(-x - 2*s*N - 2*N + t*sin_k))
    else:
        for s in range(Smax + 1):
            out += (Rk**s) * (Theta(-x - 2*s*N + t*sin_k) - Theta(-x - 2*s*N - 2*N + t*sin_k))
        for s in range(Smax + 1):
            out += (Rk**(s+1)) * (Theta(x - 2*s*N - t*sin_k) - Theta(x - 2*s*N - N - t*sin_k))
            out += (Rk**s)     * (Theta(-x + 2*s*N + t*sin_k) - Theta(-x + 2*s*N - N + t*sin_k))

    np.clip(out, 0.0, 1.0, out=out)
    return out

def s_hydro(x, t, N):
    nt = n_t_density(x, t, N)
    nt = np.clip(nt, 1e-12, 1-1e-12)
    integrand = -nt*np.log(nt) - (1-nt)*np.log(1-nt)
    return np.trapezoid(integrand, dx=dk) / (2*np.pi)

def S_hydro_sys_res(t, N):
    # finite x-window that grows with t to avoid over-integrating the far reservoir
    x_left, x_right = -N-40, int(min(t + 100, 1000))
    xs = np.arange(x_left, x_right+1, 1)
    sh = np.array([s_hydro(x, t, N) for x in xs])
    S_sys = np.trapezoid(sh[(xs >= -N) & (xs <= 0)], xs[(xs >= -N) & (xs <= 0)])
    S_res = np.trapezoid(sh[xs > 0], xs[xs > 0])
    return S_sys, S_res

# ---- Exact: build Hamiltonian for density defect (CORRECT: onsite +gc on both sides) ----
def build_h_density(N, Nb, g, gc):
    L = N + Nb
    h = np.zeros((L, L), dtype=np.complex128)
    # bulk hoppings
    for i in range(L - 1):
        h[i, i+1] = h[i+1, i] = -g
    # density defect: onsite potentials at 0 and 1 are BOTH +gc
    h[N-1, N-1] += gc
    h[N,   N  ] += gc
    # junction hopping remains -g
    return h

def S_exact_vs_t(N, Nb, g, gc, t_array):
    L = N + Nb
    h = build_h_density(N, Nb, g, gc)
    eps, U = LA.eigh(h)
    U_S = U[:N, :]
    C0 = np.zeros((L, L), dtype=np.complex128); C0[:N, :N] = np.eye(N)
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
# Compute & plot
# ===========================
print("Computing exact and hydrodynamic entropies (density defect)...")
S_exact = S_exact_vs_t(N, Nb, g, gc, t_vals)
S_sys, S_res = [], []
for t in t_vals:
    Ss, Sr = S_hydro_sys_res(t, N)
    S_sys.append(Ss); S_res.append(Sr)
S_sys = np.array(S_sys); S_res = np.array(S_res)

plt.figure(figsize=(7.5, 4.8))
plt.plot(t_vals, S_sys, color='orange', lw=2.2, label=r'System $S^{(S)}_{\rm hydro}(t)$')
plt.plot(t_vals, S_res, color='green',  lw=2.2, label=r'Reservoir $S^{(R)}_{\rm hydro}(t)$')
plt.plot(t_vals, S_exact, color='blue',  lw=2.2, label=r'Exact $S(t)$')
plt.xlabel('Time t'); plt.ylabel('Entropy')
plt.title('Comparison of Hydrodynamic and Exact Entropy (Density Defect)')
plt.legend(frameon=True); plt.grid(True, alpha=0.35); plt.tight_layout(); plt.show()
