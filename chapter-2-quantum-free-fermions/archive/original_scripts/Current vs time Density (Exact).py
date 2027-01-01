import numpy as np
import numpy.linalg as LA
import matplotlib.pyplot as plt

# ---------------- Density defect: marker-only plot (paper style) ----------------
g = 0.5
lambda_ratio = 0.8
gc = lambda_ratio * g                  # onsite strength (density defect)
Ns = [50, 100, 150]
Nb = 4096

# time grid to compute on (dense); we will subsample for plotting
t_min, t_max = 1.0, 3000.0
num_t = 2401
times = np.geomspace(t_min, t_max, num_t)   # geomspace helps late-time sampling

def to_idx(i, N): return i + (N - 1)

def initial_C0(N, Nb):
    L = N + Nb
    C0 = np.zeros((L, L), dtype=np.complex128)
    for i in range(-N+1, 1):
        C0[to_idx(i, N), to_idx(i, N)] = 1.0
    return C0

# Density defect Hamiltonian: onsite h00=h11=+gc, bond (0,1) stays -g
def build_h_density(N, Nb, g, gc):
    L = N + Nb
    h = np.zeros((L, L), dtype=np.complex128)
    # bulk hoppings
    for i in range(-N+1, Nb):
        j = i + 1
        h[to_idx(i,N), to_idx(j,N)] = -g
        h[to_idx(j,N), to_idx(i,N)] = -g
    # onsite defect
    h[to_idx(0,N), to_idx(0,N)] += gc
    h[to_idx(1,N), to_idx(1,N)] += gc
    return h

def exact_current_density(N, Nb, g, gc, times):
    h = build_h_density(N, Nb, g, gc)
    C0 = initial_C0(N, Nb)
    eps, U = LA.eigh(h)
    C0_e = U.conj().T @ C0 @ U
    i0, i1 = to_idx(0,N), to_idx(1,N)
    U0, U1 = U[i0,:], U[i1,:]
    I = np.empty_like(times, dtype=float)
    for k, t in enumerate(times):
        phase = np.exp(1j * eps * t)
        Ct_e = phase[:, None] * C0_e * phase.conj()[None, :]
        c01 = U0 @ Ct_e @ U1.conj()
        I[k] = 2.0 * gc * np.imag(c01)   # bond (0,1) hopping is g
    return I

def logspace_indices(n_points, start, stop, num):
    """Return unique integer indices roughly log-spaced in [start, stop] for array of length n_points."""
    xs = np.geomspace(start, stop, num)
    idx = np.unique(np.clip(np.round((xs - start)/(stop - start) * (n_points - 1)).astype(int), 0, n_points-1))
    return idx

plt.figure(figsize=(8, 5.2))
colors = ["C0", "C1", "C2"]
markers = ["o", "^", "D"]      # circle, triangle, diamond (paper-ish)
p_exp = 4.0/3.0

for c, mk, N in zip(colors, markers, Ns):
    I = exact_current_density(N, Nb, g, gc, times)
    I_abs = np.clip(np.abs(I), 1e-14, None)

    # choose ~35 markers per decade (tune if you want fewer/more)
    decades = np.log10([t_min, t_max])
    n_decades = decades[1] - decades[0]
    pts_per_decade = 18
    n_markers = max(20, int(pts_per_decade * n_decades))

    # start showing points near/after page time so plateau looks clean
    tP = 2.0 * N
    t_start = max(t_min, 0.9 * tP)
    idx_mask = times >= t_start
    t_sel = times[idx_mask]
    I_sel = I_abs[idx_mask]

    idx_pick = logspace_indices(len(t_sel), t_sel[0], t_sel[-1], n_markers)
    t_plot = t_sel[idx_pick]
    I_plot = I_sel[idx_pick]

    # marker-only plot (no connecting line)
    plt.scatter(t_plot, I_plot, s=22, facecolors='none', edgecolors=c, marker=mk, linewidths=1.2, label=f"N={N}")

    # vertical line for t_P
    plt.axvline(tP, color=c, ls=":", lw=1.2, alpha=0.9)

    # overlay t^{-4/3} line anchored at t* = 1.2 t_P using nearest marker value
    t_star = 1.2 * tP
    j = np.argmin(np.abs(t_plot - t_star))
    I_star = I_plot[j]
    ref = I_star * (times / t_star) ** (-p_exp)
    plt.plot(times, ref, ls="--", color=c, alpha=0.85)

# pretty axes
plt.xscale("log"); plt.yscale("log")
plt.xlim(t_min, t_max); plt.ylim(1e-3, 2.0)
plt.xlabel("Time $t$ (log scale)")
plt.ylabel(r"Exact current $|I(t)|$ (log scale)")
plt.title(r"Exact $I(t)$ — Density defect  ($\propto t^{-4/3}$ after $t_P=2N$)")

# legend without duplicate labels
handles, labels = plt.gca().get_legend_handles_labels()
by_label = dict(zip(labels, handles))
plt.legend(by_label.values(), by_label.keys(), loc="upper right", frameon=False)

plt.grid(True, which="both", ls=":", alpha=0.35)
plt.tight_layout()
plt.show()
