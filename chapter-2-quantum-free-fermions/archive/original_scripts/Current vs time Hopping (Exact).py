import numpy as np
import numpy.linalg as LA
import matplotlib.pyplot as plt

# -----------------------------------
# Exact current I(t) for HOPPING defect (Eq. 8)
# I(t) = 2 g_c * Im <c_0^\dagger c_1>(t)
# Three N values: 50, 100, 150
# Log–log plot with t^{-3/2} overlay
# -----------------------------------

g = 0.5
lambda_ratio = 0.8
gc = lambda_ratio * g
Ns = [50, 100, 150]
Nb = 4096  # same as paper

# Time grid (avoid t=0)
t_min, t_max = 1.0, 3000.0
num_t = 2401
times = np.linspace(t_min, t_max, num_t)

# ===== Utilities =====

def to_idx(i, N):
    return i + (N - 1)

def initial_C0(N, Nb):
    L = N + Nb
    C0 = np.zeros((L, L), dtype=np.complex128)
    for i in range(-N+1, 1):
        C0[to_idx(i, N), to_idx(i, N)] = 1.0
    return C0

def moving_average(y, win=11):
    if win % 2 == 0: win += 1
    pad = win // 2
    ypad = np.pad(y, (pad, pad), mode='edge')
    ker = np.ones(win) / win
    return np.convolve(ypad, ker, mode='valid')

# ===== Hamiltonian for hopping defect =====

def build_h_hopping(N, Nb, g, gc):
    L = N + Nb
    h = np.zeros((L, L), dtype=np.complex128)
    for i in range(-N+1, Nb):
        j = i + 1
        h[to_idx(i,N), to_idx(j,N)] = -g
        h[to_idx(j,N), to_idx(i,N)] = -g
    # Hopping defect: weaker link at (0,1)
    h[to_idx(0,N), to_idx(1,N)] = -gc
    h[to_idx(1,N), to_idx(0,N)] = -gc
    return h

# ===== Compute exact current =====

def exact_current_hopping(N, Nb, g, gc, times, smooth_win=11):
    h = build_h_hopping(N, Nb, g, gc)
    C0 = initial_C0(N, Nb)
    eps, U = LA.eigh(h)
    C0_e = U.conj().T @ C0 @ U
    i0, i1 = to_idx(0,N), to_idx(1,N)
    U0, U1 = U[i0,:], U[i1,:]

    I = np.empty_like(times)
    for k, t in enumerate(times):
        phase = np.exp(1j * eps * t)
        Ct_e = phase[:, None] * C0_e * phase.conj()[None, :]
        c01 = U0 @ Ct_e @ U1.conj()
        I[k] = 2.0 * gc * np.imag(c01)

    I = np.where(I > 0, I, np.nan)
    I_s = moving_average(I, win=smooth_win)
    return I_s

# ===== Plot =====

plt.figure(figsize=(8, 5.2))
colors = ["C0", "C1", "C2"]
p_exp = 1.5  # t^{-3/2}

for c, N in zip(colors, Ns):
    I_s = exact_current_hopping(N, Nb, g, gc, times)
    plt.plot(times, I_s, lw=2.2, color=c, label=f"N={N}")

    # Page time
    tP = 2 * N
    plt.axvline(tP, color=c, ls=":", lw=1.5, alpha=0.9)

    # Overlay power-law
    t_star = 1.2 * tP
    idx_star = np.nanargmin(np.abs(times - t_star))
    if not np.isnan(I_s[idx_star]):
        I_star = I_s[idx_star]
        ref = np.full_like(times, np.nan)
        m = times >= t_star
        ref[m] = I_star * (times[m] / t_star)**(-p_exp)
        plt.plot(times, ref, ls="--", color=c, alpha=0.9)

plt.xscale("log"); plt.yscale("log")
plt.xlim(t_min, t_max)
plt.ylim(1e-3, 2.0)
plt.xlabel("Time $t$ (log scale)")
plt.ylabel(r"Exact current $I(t)$ (log scale)")
plt.title(r"Exact $I(t)$ — Hopping defect ($\propto t^{-3/2}$ after $t_P=2N$)")
plt.legend(title="System size", loc="upper right")
plt.grid(True, which="both", ls=":", alpha=0.35)
plt.tight_layout()
plt.show()
