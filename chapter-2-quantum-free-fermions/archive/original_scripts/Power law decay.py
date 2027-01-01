import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# Matplotlib settings (as requested)
# -------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 14,
    "axes.labelsize": 16,
    "legend.fontsize": 13,
    "lines.linewidth": 2.5
})

# -------------------------------------------------
# Common parameters
# -------------------------------------------------
N  = 80
Nb = 4096
g  = 0.5
L  = N + Nb

t_min, t_max, nt = 1.0, 3000.0, 1000
t_vals = np.linspace(t_min, t_max, nt)

# =================================================
# 1. CONFORMAL DEFECT
# =================================================
gc = 0.8 * g
tP = 2 * N

h = np.zeros((L, L), dtype=complex)

for i in range(L - 1):
    h[i, i+1] = h[i+1, i] = -g

h[N-1, N] = h[N, N-1] = -gc

ons = np.sqrt(max(g*g - gc*gc, 0.0))
h[N-1, N-1] = +ons
h[N,   N  ] = -ons

eps, U = np.linalg.eigh(h)
U_S = U[:N, :]

C0 = np.zeros((L, L), dtype=complex)
C0[:N, :N] = np.eye(N)
C0_e = U.conj().T @ C0 @ U

def entropy_conf(t):
    phase = np.exp(1j * eps * t)
    Ct_e = C0_e * np.outer(phase, phase.conj())
    Cs = U_S @ Ct_e @ U_S.conj().T
    vals = np.clip(np.linalg.eigvalsh(Cs).real, 1e-12, 1-1e-12)
    return -np.sum((1-vals)*np.log(1-vals) + vals*np.log(vals))

S_conf = np.array([entropy_conf(t) for t in t_vals])

idx0 = int(0.85 * len(t_vals))
Sw = S_conf[idx0:]
dSw = np.diff(Sw)
bad = np.where(dSw >= 0)[0]
Sinf_conf = np.mean(Sw if bad.size == 0 else Sw[:bad[0]+1])

post = t_vals > tP
t_conf = t_vals[post]
dS_conf = np.clip(S_conf[post] - Sinf_conf, 1e-14, None)

# reference slope -1
p_ref = 1.0
j0 = len(t_conf)//3
K = dS_conf[j0]*(t_conf[j0]**p_ref)
ref_conf = K/(t_conf**p_ref)

# =================================================
# 2. HOPPING DEFECT
# =================================================
gc = 0.4
tP = 2 * N

h = np.zeros((L, L), dtype=complex)

for i in range(L - 1):
    if i == N - 1:
        h[i, i+1] = h[i+1, i] = -gc
    else:
        h[i, i+1] = h[i+1, i] = -g

eps, U = np.linalg.eigh(h)
U_S = U[:N, :]

C0 = np.zeros((L, L), dtype=complex)
C0[:N, :N] = np.eye(N)
C0_e = U.conj().T @ C0 @ U

def entropy_hop(t):
    phase = np.exp(1j * eps * t)
    Ct_e = C0_e * np.outer(phase, phase.conj())
    Cs = U_S @ Ct_e @ U_S.conj().T
    vals = np.clip(np.linalg.eigvalsh(Cs).real, 1e-12, 1-1e-12)
    return -np.sum((1-vals)*np.log(1-vals) + vals*np.log(vals))

S_hop = np.array([entropy_hop(t) for t in t_vals])

idx0 = int(0.85 * len(t_vals))
Sw = S_hop[idx0:]
dSw = np.diff(Sw)
bad = np.where(dSw >= 0)[0]
Sinf_hop = np.mean(Sw if bad.size == 0 else Sw[:bad[0]+1])

post = t_vals > tP
t_hop = t_vals[post]
dS_hop = np.clip(S_hop[post] - Sinf_hop, 1e-14, None)

# reference slope -1/2
j0 = len(t_hop)//3
K = dS_hop[j0]*np.sqrt(t_hop[j0])
ref_hop = K/np.sqrt(t_hop)

# =================================================
# 3. DENSITY DEFECT
# =================================================
lam = 0.8
gc = lam*g
tP = N/g

h = np.zeros((L, L), dtype=complex)

for i in range(L - 1):
    h[i, i+1] = h[i+1, i] = -g

h[N-1, N-1] += +gc
h[N,   N  ] += +gc

eps, U = np.linalg.eigh(h)
U_S = U[:N, :]

C0 = np.zeros((L, L), dtype=complex)
C0[:N, :N] = np.eye(N)
C0_e = U.conj().T @ C0 @ U

def entropy_den(t):
    phase = np.exp(1j * eps * t)
    Ct_e = C0_e * np.outer(phase, phase.conj())
    Cs = U_S @ Ct_e @ U_S.conj().T
    vals = np.clip(np.linalg.eigvalsh(Cs).real, 1e-12, 1-1e-12)
    return -np.sum((1-vals)*np.log(1-vals) + vals*np.log(vals))

S_den = np.array([entropy_den(t) for t in t_vals])

post = t_vals > tP
t_den = t_vals[post]
S_post = S_den[post]

i1, i2 = int(0.20*len(t_den)), int(0.85*len(t_den))
x = t_den[i1:i2]**(-1/3)
y = S_post[i1:i2]
A,B = np.polyfit(x,y,1)
Sinf_den = B

dS_den = np.clip(S_post-Sinf_den,1e-14,None)

p_ref = 1/3
j0 = len(t_den)//3
K = dS_den[j0]*(t_den[j0]**p_ref)
ref_den = K/(t_den**p_ref)

# =================================================
# COMBINED POWER-LAW FIGURE (clean scaling window)
# =================================================

# scaling windows (remove transient + finite-size collapse)
mask_conf = (t_conf > 300) & (t_conf < 1800)
mask_hop  = (t_hop  > 300) & (t_hop  < 1800)
mask_den  = (t_den  > 300) & (t_den  < 1800)

t_conf_w, dS_conf_w = t_conf[mask_conf], dS_conf[mask_conf]
t_hop_w,  dS_hop_w  = t_hop[mask_hop],  dS_hop[mask_hop]
t_den_w,  dS_den_w  = t_den[mask_den],  dS_den[mask_den]

# anchor reference slopes in the middle of scaling window
j_conf = len(t_conf_w)//2
j_hop  = len(t_hop_w)//2
j_den  = len(t_den_w)//2

ref_conf = dS_conf_w[j_conf]*(t_conf_w/t_conf_w[j_conf])**(-1)
ref_hop  = dS_hop_w[j_hop]*(t_hop_w/t_hop_w[j_hop])**(-0.5)
ref_den  = dS_den_w[j_den]*(t_den_w/t_den_w[j_den])**(-1/3)

plt.figure(figsize=(6,4))

plt.loglog(t_conf_w, dS_conf_w, label='Conformal defect')
plt.loglog(t_hop_w,  dS_hop_w,  label='Hopping defect')
plt.loglog(t_den_w,  dS_den_w,  label='Density defect')

plt.loglog(t_conf_w, ref_conf, '--')
plt.loglog(t_hop_w,  ref_hop,  '--')
plt.loglog(t_den_w,  ref_den,  '--')

plt.xlabel('t')
plt.ylabel(r'$\Delta S(t)=S(t)-S_\infty$')
plt.title('Late-time power-law decay of entanglement entropy')

plt.grid(True, which='both')
plt.legend()
plt.tight_layout()

plt.savefig("power_law_entropy_decay.pdf")
plt.show()