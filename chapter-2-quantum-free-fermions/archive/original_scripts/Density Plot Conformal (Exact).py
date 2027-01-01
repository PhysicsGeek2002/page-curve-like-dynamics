import numpy as np
import numpy.linalg as LA
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 14,
    "axes.labelsize": 16,
    "legend.fontsize": 13,
    "lines.linewidth": 2.5
})
# ---------------------------
# Conformal defect ONLY
# ---------------------------
g = 0.5
lambda_ratio = 0.8          # λ = g_c / g  (0 < λ ≤ 1; g > g_c as you noted)
gc = lambda_ratio * g
N = 80                      # initially filled system: sites -N+1..0
Nb = 4096                  # empty reservoir: sites 1..Nb
times = [40.0, 80.0, 120.0, 160.0, 200.0, 300.0]  # more snapshots

# Focus the x-window near the junction (0) to avoid long flat tails at large x>0.
# You can tweak these to zoom further in/out.
x_left = -N - 20            # include a bit beyond the left boundary image region
x_right = 400               # show some of the reservoir side where the front propagates

# ---------------------------
# Index map: real site i -> array index [0..L-1]
# ---------------------------
def to_idx(i, N):
    return i + (N - 1)

# ---------------------------
# Build Hamiltonian h for conformal defect
# ---------------------------
L = N + Nb
h = np.zeros((L, L), dtype=np.complex128)

# bulk nearest-neighbor hoppings -g
for i in range(-N+1, Nb):
    j = i + 1
    if -N+1 <= i <= Nb-1 and -N+1 <= j <= Nb:
        h[to_idx(i,N), to_idx(j,N)] = -g
        h[to_idx(j,N), to_idx(i,N)] = -g

# Conformal defect (Eq. 2): modify only the junction entries
h[to_idx(0,N), to_idx(1,N)] = -gc
h[to_idx(1,N), to_idx(0,N)] = -gc
onsite = np.sqrt(max(g*g - gc*gc, 0.0))
h[to_idx(0,N), to_idx(0,N)] =  onsite
h[to_idx(1,N), to_idx(1,N)] = -onsite

# ---------------------------
# Initial correlation matrix C(0)
# filled on [-N+1..0], empty otherwise
# ---------------------------
C0 = np.zeros((L, L), dtype=np.complex128)
for i in range(-N+1, 1):
    C0[to_idx(i,N), to_idx(i,N)] = 1.0

# ---------------------------
# Diagonalize once and precompute C0 in energy basis
# ---------------------------
eps, U = LA.eigh(h)
C0_e = U.conj().T @ C0 @ U

def density_profile_at_time(t):
    """Return rho(i,t) for all i in [-N+1..Nb] as a 1D array of length L."""
    phase = np.exp(1j * eps * t)
    Ct_e = C0_e * np.outer(phase, phase.conj())
    C_t = U @ Ct_e @ U.conj().T
    return np.real(np.diag(C_t))

# ---------------------------
# Plot densities in a zoomed x-window
# ---------------------------
# Build the physical x-grid and select the indices to plot
xs_full = np.arange(-N+1, Nb+1)  # x == site index i
mask = (xs_full >= x_left) & (xs_full <= x_right)
xs = xs_full[mask]

plt.figure(figsize=(6, 4))
for t in times:
    rho_full = density_profile_at_time(t)
    plt.plot(xs, rho_full[mask], label=f"t = {t:g}")

plt.axvline(0, ls="--", lw=0.8)

plt.xlim(x_left, x_right)
plt.ylim(-0.05, 1.05)

plt.xlabel(r"Position $x$")
plt.ylabel(r"Density $\rho(x,t)$")

plt.legend(ncol=2, frameon=False)
plt.tick_params(direction="in", top=True, right=True)
plt.tight_layout()
plt.savefig("Density_Plot_Conformal_Exact.pdf", bbox_inches="tight")
plt.show()
plt.close()