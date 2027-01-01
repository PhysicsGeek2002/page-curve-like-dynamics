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
# Density defect ONLY
# ---------------------------
g = 0.5
lambda_ratio = 0.8          # λ = g_c / g  (0 < λ ≤ 1; g > g_c as you noted)
gc = lambda_ratio * g
N = 80                      # initially filled system: sites -N+1..0
Nb = 4096                   # empty reservoir: sites 1..Nb
times = [40.0, 80.0, 120.0, 160.0, 200.0, 300.0]

# Zoomed window near junction
x_left = -N - 20
x_right = 400

# ---------------------------
# Index map: real site i -> array index [0..L-1]
# ---------------------------
def to_idx(i, N):
    return i + (N - 1)

# ---------------------------
# Build Hamiltonian h for density defect
# ---------------------------
L = N + Nb
h = np.zeros((L, L), dtype=np.complex128)

# bulk nearest-neighbor hoppings -g
for i in range(-N+1, Nb):
    j = i + 1
    if -N+1 <= i <= Nb-1 and -N+1 <= j <= Nb:
        h[to_idx(i, N), to_idx(j, N)] = -g
        h[to_idx(j, N), to_idx(i, N)] = -g

# Density defect (Eq. 3): onsite terms only, hopping remains -g
h[to_idx(0, N), to_idx(0, N)] += gc
h[to_idx(1, N), to_idx(1, N)] += gc

# ---------------------------
# Initial correlation matrix C(0)
# ---------------------------
C0 = np.zeros((L, L), dtype=np.complex128)
for i in range(-N+1, 1):   # fill -N+1..0
    C0[to_idx(i, N), to_idx(i, N)] = 1.0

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
xs_full = np.arange(-N+1, Nb+1)
mask = (xs_full >= x_left) & (xs_full <= x_right)
xs = xs_full[mask]

plt.figure(figsize=(6,4))

for t in times:
    rho_full = density_profile_at_time(t)
    plt.plot(xs, rho_full[mask], label=f"t = {t:g}")

plt.axvline(0, ls="--", lw=0.8)

plt.xlim(x_left, x_right)
plt.ylim(-0.05, 1.05)

plt.xlabel(r"Position $x$")
plt.ylabel(r"$\rho(x,t)$")

plt.legend(ncol=2, frameon=False)
plt.tick_params(direction="in", top=True, right=True)

plt.tight_layout()

plt.savefig("Density_Plot_DensityDefect_Exact.pdf", bbox_inches="tight")

plt.show()
plt.close()