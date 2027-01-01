import numpy as np
import numpy.linalg as LA
import matplotlib.pyplot as plt

# -------------------- Model params --------------------
g = 0.5
lambda_ratio = 0.8
gc = lambda_ratio * g            # onsite strength for density defect
Ns = [50, 100, 150]
Nb = 4096

# Time grid for computation (dense, geom helps late times)
t_min, t_max = 1.0, 3000.0
num_t = 2401
times = np.geomspace(t_min, t_max, num_t)

# -------------------- Helpers --------------------
def to_idx(i, N): return i + (N - 1)

def initial_C0(N, Nb):
    L = N + Nb
    C0 = np.zeros((L, L), dtype=np.complex128)
    for i in range(-N+1, 1):
        C0[to_idx(i, N), to_idx(i, N)] = 1.0
    return C0

# Density defect: onsite h00=h11=+gc; bond (0,1) remains -g
def build_h_density(N, Nb, g, gc):
    L = N + Nb
    h = np.zeros((L, L), dtype=np.complex128)
    # bulk hoppings
    for i in range(-N+1, Nb):
        j = i + 1
        h[to_idx(i,N), to_idx(j,N)] = -g
        h[to_idx(j,N), to_idx(i,N)] = -g
    # onsite defect at 0 and 1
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
        I[k] = 2.0 * g * np.imag(c01)   # current across bond (0,1)
    return I

def logspace_indices(array_len, start_val, stop_val, n_points):
    xs = np.geomspace(start_val, stop_val, n_points)
    idx = np.unique(np.clip(np.round((xs - start_val)/(stop_val - start_val) * (array_len - 1)).astype(int), 0, array_len-1))
    return idx

# -------------------- Compute --------------------
results = {}
for N in Ns:
    I = exact_current_density(N, Nb, g, gc, times)
    results[N] = np.clip(np.abs(I), 1e-14, None)  # use |I|; floor for log plots

# -------------------- Plot: two panels --------------------
fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
colors = ["C0", "C1", "C2"]
markers = ["o", "^", "D"]
p_exp = 4.0/3.0

for c, mk, N in zip(colors, markers, Ns):
    Iabs = results[N]
    tP = 2.0 * N

    # ---------- Left: early-time plateau (linear x, log y) ----------
    mask_early = times <= 1.1 * tP
    axL.plot(times[mask_early], Iabs[mask_early], color=c, lw=2.0, label=f"N={N}")
    axL.axvline(tP, color=c, ls=":", lw=1.2, alpha=0.9)

    # ---------- Right: late-time decay (log–log, marker-only) ----------
    # show points starting near tP; subsample to paper-like dots
    mask_late = times >= 0.9 * tP
    t_late, I_late = times[mask_late], Iabs[mask_late]
    # ~20 markers per decade
    decades = np.log10([max(t_min, 0.9*tP), t_max])
    pts_per_decade = 18
    n_markers = max(24, int(pts_per_decade * (decades[1]-decades[0])))
    idx_pick = logspace_indices(len(t_late), t_late[0], t_late[-1], n_markers)
    axR.scatter(t_late[idx_pick], I_late[idx_pick], s=22, facecolors='none', edgecolors=c,
                marker=mk, linewidths=1.2, label=f"N={N}")
    axR.axvline(tP, color=c, ls=":", lw=1.2, alpha=0.9)

    # t^{-4/3} guide anchored at t* = 1.2 tP using nearest marker
    t_star = 1.2 * tP
    j = np.argmin(np.abs(t_late[idx_pick] - t_star))
    I_star = I_late[idx_pick][j]
    ref = I_star * (times / t_star) ** (-p_exp)
    axR.plot(times, ref, ls="--", color=c, alpha=0.9)

# ----- Final axis cosmetics -----
# Left panel
axL.set_xscale('linear')
axL.set_yscale('log')
axL.set_xlim(0, max(500, int(2.2*max(Ns))))
axL.set_xlabel("Time $t$ (linear)")
axL.set_ylabel(r"Exact current $|I(t)|$ (log scale)")
axL.set_title(r"Plateau region ($t \lesssim 2N$)")
axL.grid(True, ls=":", alpha=0.35)

# Right panel
axR.set_xscale('log')
axR.set_yscale('log')
axR.set_xlim(t_min, t_max)
axR.set_ylim(1e-3, 2.0)
axR.set_xlabel("Time $t$ (log scale)")
axR.set_title(r"Late-time decay ($\propto t^{-4/3}$ after $t_P=2N$)")
axR.grid(True, which="both", ls=":", alpha=0.35)

# Legends
handlesL, labelsL = axL.get_legend_handles_labels()
handlesR, labelsR = axR.get_legend_handles_labels()
by_labelL = dict(zip(labelsL, handlesL))
by_labelR = dict(zip(labelsR, handlesR))
axL.legend(by_labelL.values(), by_labelL.keys(), frameon=False)
axR.legend(by_labelR.values(), by_labelR.keys(), frameon=False, loc="upper right")

plt.suptitle(r"Exact $I(t)$ — Density defect (plateau and $t^{-4/3}$ tail)", y=1.03, fontsize=13)
plt.tight_layout()
plt.show()
