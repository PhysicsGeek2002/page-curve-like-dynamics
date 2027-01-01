import numpy as np
import matplotlib.pyplot as plt

# Parameters
N = 80
Nb = 4096
g = 0.5
gc = 0.4
L = N + Nb
t_vals = np.linspace(0, 3000, 500)

# Build Hamiltonian (dense; fine since we diagonalize once)
h = np.zeros((L, L), dtype=complex)
for i in range(L - 1):
    if i == N - 1:
        h[i, i + 1] = h[i + 1, i] = -gc
    else:
        h[i, i + 1] = h[i + 1, i] = -g

# Diagonalize once
eps, U = np.linalg.eigh(h)  # h = U diag(eps) U†

# Initial correlation matrix (filled system)
C0 = np.zeros((L, L), dtype=complex)
C0[:N, :N] = np.eye(N)

# Transform C0 to energy basis
C0_e = U.conj().T @ C0 @ U


def compute_entropy_diag(t):
    # Apply diagonal time evolution in energy basis
    phase = np.exp(1j * eps * t)
    Ct_e = C0_e * np.outer(phase, phase.conj())

    # Back to position basis
    Cs = (U @ Ct_e @ U.conj().T)[:N, :N]

    # Compute EE
    evals = np.clip(np.linalg.eigvalsh(Cs), 1e-12, 1 - 1e-12)
    S = -np.sum((1 - evals) * np.log(1 - evals) + evals * np.log(evals))
    return S


# Compute S(t)
S_hopping = [compute_entropy_diag(t) for t in t_vals]

# Plot
plt.plot(t_vals, S_hopping, label=f'Hopping Defect (N={N}, Nb={Nb})')
plt.xlabel('Time t')
plt.ylabel('Entanglement Entropy S(t)')
plt.title('EE for Hopping Defect')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
