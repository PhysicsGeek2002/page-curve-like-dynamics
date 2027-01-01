import numpy as np
import matplotlib.pyplot as plt

# ---------------------------
# Matplotlib settings
# ---------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 14,
    "axes.labelsize": 16,
    "legend.fontsize": 13,
    "lines.linewidth": 2.5
})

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

tP = N / g

# ---------------------------
# Build single-particle Hamiltonian (open chain) — DENSITY DEFECT
# ---------------------------
h = np.zeros((L, L), dtype=complex)

for i in range(L - 1):
    h[i, i+1] = h[i+1, i] = -g

h[N-1, N-1] += +gc
h[N,   N  ] += +gc

# ---------------------------
# Diagonalize once
# ---------------------------
eps, U = np.linalg.eigh(h)
U_S = U[:N, :]

# ---------------------------
# Initial correlation
# ---------------------------
C0 = np.zeros((L, L), dtype=complex)
C0[:N, :N] = np.eye(N)
C0_e = U.conj().T @ C0 @ U

def entropy_at_time(t):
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
# Estimate S_inf via t^{-1/3} tail fit
# ---------------------------
post = t_vals > tP
t_post = t_vals[post]
S_post = S[post]

i1, i2 = int(0.20*len(t_post)), int(0.85*len(t_post))
x = t_post[i1:i2] ** (-1/3)
y = S_post[i1:i2]

A_tail, B_tail = np.polyfit(x, y, 1)
S_inf = B_tail

dS = np.clip(S_post - S_inf, 1e-14, None)

# ---------------------------
# Log–log slope measurement
# ---------------------------
j1, j2 = int(0.25*len(t_post)), int(0.90*len(t_post))
m, b = np.polyfit(np.log(t_post[j1:j2]), np.log(dS[j1:j2]), 1)
alpha_hat = -m

print(f"S_inf (fit via t^(-1/3)) = {S_inf:.6f}")
print(f"Fitted log–log exponent alpha ≈ {alpha_hat:.4f} (target 1/3 ≈ 0.3333)")

# ---------------------------
# Reference slope
# ---------------------------
p_ref = 1/3
j0 = len(t_post)//3
K = dS[j0] * (t_post[j0] ** p_ref)
ref = K / (t_post ** p_ref)

# ---------------------------
# Log-log decay plot
# ---------------------------
plt.figure(figsize=(6,4))
plt.loglog(t_post, dS, label=r'$\Delta S(t)=S(t)-S_\infty$')
plt.loglog(t_post, ref, '--', label=r'ref. slope $-1/3$')

plt.xlabel('t')
plt.ylabel(r'$\Delta S(t)$')
plt.title(fr'Late-time decay (log-log), fitted exponent = {alpha_hat:.3f}')
plt.grid(True, which='both')
plt.legend()
plt.tight_layout()

plt.savefig("density_power_law_decay.pdf")

plt.show()