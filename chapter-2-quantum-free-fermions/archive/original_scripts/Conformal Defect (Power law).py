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
# Parameters (paper-like)
# ---------------------------
N  = 80
Nb = 4096
g  = 0.5
gc = 0.8 * g                  # λ = 0.8  -> gc = λ g
L  = N + Nb

t_min, t_max, nt = 1.0, 3000.0, 1000
t_vals = np.linspace(t_min, t_max, nt)
tP = 2 * N

# ---------------------------
# Build single-particle Hamiltonian (open chain) — CONFORMAL DEFECT
# ---------------------------
h = np.zeros((L, L), dtype=complex)

# bulk hopping -g
for i in range(L - 1):
    h[i, i+1] = h[i+1, i] = -g

# defect bond between site N-1 (last of system) and N (first of reservoir)
h[N-1, N] = h[N, N-1] = -gc

# conformal onsite terms ±sqrt(g^2 - gc^2)
ons = np.sqrt(max(g*g - gc*gc, 0.0))
h[N-1, N-1] =  +ons
h[N,   N  ] =  -ons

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
# Estimate S_inf from a clean late window (pre-echo)
# ---------------------------
idx0 = int(0.85 * len(t_vals))
Sw = S[idx0:]
dSw = np.diff(Sw)
bad = np.where(dSw >= 0)[0]
S_inf = np.mean(Sw if bad.size == 0 else Sw[:bad[0]+1])

# ---------------------------
# Post–Page-time window and slope reference
# ---------------------------
post = t_vals > tP
t_post = t_vals[post]
dS = np.clip(S[post] - S_inf, 1e-14, None)

# reference line ~ t^{-1}
p_ref = 1.0
j0 = len(t_post) // 3
K = dS[j0] * (t_post[j0]**p_ref)
ref = K / (t_post**p_ref)

# ---------------------------
# Log-log decay plot only
# ---------------------------
plt.figure(figsize=(6, 4))
plt.loglog(t_post, dS, label=r'$\Delta S(t)=S(t)-S_\infty$')
plt.loglog(t_post, ref, '--', label=r'ref. slope $-1$')
plt.xlabel('t')
plt.ylabel(r'$\Delta S(t)$')
plt.title('Late-time decay (log-log)')
plt.grid(True, which='both')
plt.legend()
plt.tight_layout()

# vector PDF export
plt.savefig("conformal_power_law_decay.pdf")

plt.show()