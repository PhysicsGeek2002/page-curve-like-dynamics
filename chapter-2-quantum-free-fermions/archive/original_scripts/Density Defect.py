import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# Parameters
# ---------------------------
N  = 80
Nb = 4096
g  = 0.5
lam = 0.8
gc = lam * g
L  = N + Nb

t_min, t_max, nt = 1.0, 3000.0, 1000
t_vals = np.linspace(t_min, t_max, nt)

# max group velocity for TB: v_max = 2g
# a common Page-time proxy is tP ~ 2N / v_max = N / g
tP = N / g   # equals 160 here; your earlier 2N also equals 160 since g=0.5

# ---------------------------
# Build single-particle Hamiltonian (open chain) — DENSITY DEFECT
# ---------------------------
h = np.zeros((L, L), dtype=complex)

# bulk hopping -g everywhere (including the junction bond)
for i in range(L - 1):
    h[i, i+1] = h[i+1, i] = -g

# DENSITY impurity: SAME-SIGN onsite shifts on both sides of the junction
# Left junction site index: N-1 ; Right junction site index: N
h[N-1, N-1] += +gc
h[N,   N  ] += +gc   # <-- FIXED: was -gc before; must be +gc for density defect

# ---------------------------
# Diagonalize once
# ---------------------------
eps, U = np.linalg.eigh(h)
U_S = U[:N, :]  # system block

# ---------------------------
# Initial correlation (filled block of size N on the left)
# ---------------------------
C0 = np.zeros((L, L), dtype=complex)
C0[:N, :N] = np.eye(N)
C0_e = U.conj().T @ C0 @ U

def entropy_at_time(t):
    # time-evolve in eigenbasis: C_e(t)_{mn} = C_e(0)_{mn} * e^{i (eps_m - eps_n) t}
    phase = np.exp(1j * eps * t)
    Ct_e = C0_e * np.outer(phase, phase.conj())
    Cs = U_S @ Ct_e @ U_S.conj().T
    vals = np.clip(np.linalg.eigvalsh(Cs).real, 1e-12, 1-1e-12)
    return -np.sum((1-vals)*np.log(1-vals) + vals*np.log(vals))

# ---------------------------
# Exact S(t)
# ---------------------------
S = np.array([entropy_at_time(t) for t in t_vals])

# ---------------------------
# Estimate S_inf robustly for density defect:
# Fit S(t) ≈ S_inf + A * t^{-1/3} on a late-time window
# ---------------------------
post = t_vals > tP
t_post = t_vals[post]
S_post = S[post]

# choose a stable tail window (adjust fractions if needed)
i1, i2 = int(0.20*len(t_post)), int(0.85*len(t_post))
x = t_post[i1:i2] ** (-1.0/3.0)
y = S_post[i1:i2]
# linear fit: y ≈ B + A x
A_tail, B_tail = np.polyfit(x, y, 1)
S_inf = B_tail

# ΔS(t) and guard against numerical noise
dS = np.clip(S_post - S_inf, 1e-14, None)

# ---------------------------
# Measure log–log slope of ΔS vs t (should approach -1/3)
# ---------------------------
j1, j2 = int(0.25*len(t_post)), int(0.90*len(t_post))
m, b = np.polyfit(np.log(t_post[j1:j2]), np.log(dS[j1:j2]), 1)
alpha_hat = -m  # expected ≈ 1/3

print(f"S_inf (fit via t^(-1/3)) = {S_inf:.6f}")
print(f"Fitted log–log exponent alpha ≈ {alpha_hat:.4f} (target 1/3 ≈ 0.3333)")

# ---------------------------
# Reference overlay with exponent -1/3
# ---------------------------
p_ref = 1.0/3.0
j0 = len(t_post) // 3
K = dS[j0] * (t_post[j0] ** p_ref)
ref = K / (t_post ** p_ref)

# ---------------------------
# Plots
# ---------------------------
plt.figure(figsize=(6.4, 4.2))
plt.plot(t_vals, S, label='Exact $S(t)$')
plt.axvline(tP, ls='--', alpha=0.6, label=rf'$t_P \approx N/g = {tP:.0f}$')
plt.xlabel('t'); plt.ylabel('S')
plt.title('Density defect: entanglement entropy (linear scale)')
plt.grid(True); plt.legend(); plt.tight_layout()

plt.figure(figsize=(6.4, 4.2))
plt.loglog(t_post, dS, label=r'$\Delta S(t)=S(t)-S_\infty$')
plt.loglog(t_post, ref, '--', label=r'ref. slope $-1/3$')
plt.xlabel('t'); plt.ylabel(r'$\Delta S(t)$')
plt.title(fr'Late-time decay (log–log), fitted exponent = {alpha_hat:.3f}')
plt.grid(True, which='both'); plt.legend(); plt.tight_layout()
plt.show()
