import numpy as np
import numpy.linalg as LA
import matplotlib.pyplot as plt

# ---------------------------
# Exact current I(t) via Eq. (8) for CONFORMAL defect
# I(t) = 2 g_c * Im <c_0^\dagger c_1>(t)
# Three sizes N = 50, 100, 150; log–log plot; t^{-2} overlays
# ---------------------------

g = 0.5
lambda_ratio = 0.8
gc = lambda_ratio * g

Ns = [50, 100, 150]
Nb = 4096                      # large reservoir; keep same for all N

# Time grid (avoid t=0 on log axis)
t_min, t_max = 1.0, 3000.0
num_t = 2401                   # Δt ~ 1.25
times = np.linspace(t_min, t_max, num_t)

def to_idx(i, N):
    """Map physical site i in [-N+1..0..Nb] to array index [0..N+Nb-1]."""
    return i + (N - 1)

def build_h_conformal(N, Nb, g, gc):
    """Single-particle Hamiltonian for conformal defect."""
    L = N + Nb
    h = np.zeros((L, L), dtype=np.complex128)

    # bulk hoppings -g
    for i in range(-N+1, Nb):
        j = i + 1
        h[to_idx(i,N), to_idx(j,N)] = -g
        h[to_idx(j,N), to_idx(i,N)] = -g

    # conformal defect at (0,1): h01=h10=-gc; onsite ±sqrt(g^2 - gc^2)
    h[to_idx(0,N), to_idx(1,N)] = -gc
    h[to_idx(1,N), to_idx(0,N)] = -gc
    onsite = np.sqrt(max(g*g - gc*gc, 0.0))
    h[to_idx(0,N), to_idx(0,N)] =  onsite
    h[to_idx(1,N), to_idx(1,N)] = -onsite
    return h

def initial_C0(N, Nb):
    """C(0): filled on [-N+1..0], empty elsewhere."""
    L = N + Nb
    C0 = np.zeros((L, L), dtype=np.complex128)
    for i in range(-N+1, 1):
        C0[to_idx(i,N), to_idx(i,N)] = 1.0
    return C0

def exact_current_conformal(N, Nb, g, gc, times):
    """Return I(t) array for given N via Eq. (8)."""
    h = build_h_conformal(N, Nb, g, gc)
    C0 = initial_C0(N, Nb)

    # Diagonalize once: h = U diag(eps) U^\dagger
    eps, U = LA.eigh(h)
    # Transform C0 to energy basis
    C0_e = U.conj().T @ C0 @ U

    i0 = to_idx(0, N)
    i1 = to_idx(1, N)
    U0 = U[i0, :]
    U1 = U[i1, :]

    I = np.empty_like(times, dtype=np.float64)
    for k, t in enumerate(times):
        phase = np.exp(1j * eps * t)
        Ct_e = (phase[:, None]) * C0_e * (phase.conj()[None, :])
        c01 = U0 @ Ct_e @ U1.conj()
        I[k] = 2.0 * gc * np.imag(c01)   # Eq. (8)
    # For log plotting, mask any tiny nonpositives (rare)
    I = np.where(I > 0, I, np.nan)
    return I

# ---------- compute & plot ----------
plt.figure(figsize=(8, 5.2))
colors = ["C0", "C1", "C2"]

for c, N in zip(colors, Ns):
    I = exact_current_conformal(N, Nb, g, gc, times)
    plt.plot(times, I, lw=2, color=c, label=f"N={N}")

    # Page time t_P = 2N
    tP = 2.0 * N
    plt.axvline(tP, color=c, ls=":", lw=1.5, alpha=0.9)

    # t^{-2} guide starting at t* = 1.2 t_P, normalized there
    t_star = 1.2 * tP
    idx_star = np.nanargmin(np.abs(times - t_star))
    if not np.isnan(I[idx_star]):
        I_star = I[idx_star]
        ref = np.full_like(times, np.nan)
        m = times >= t_star
        ref[m] = I_star * (times[m] / t_star)**(-2.0)
        plt.plot(times, ref, ls="--", color=c, alpha=0.9)

# Log–log axes to match GHD plot
plt.xscale("log"); plt.yscale("log")
plt.xlim(t_min, t_max)
plt.ylim(1e-3, 2.0)

plt.xlabel("Time $t$ (log scale)")
plt.ylabel(r"Exact current $I(t)$ (log scale)")
plt.title(r"Exact $I(t)$ — Conformal defect  ($\propto t^{-2}$ after $t_P=2N$)")
plt.legend(title="System size", loc="upper right")
plt.grid(True, which="both", ls=":", alpha=0.35)
plt.tight_layout()
plt.show()
