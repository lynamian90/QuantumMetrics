import numpy as np
from scipy.optimize import minimize


def von_neumann_entropy(rho):
    """Calculate the von Neumann entropy of a density matrix."""
    eigenvalues = np.linalg.eigvalsh(rho)
    # Filter out zero eigenvalues to avoid log(0)
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    return -np.sum(eigenvalues * np.log2(eigenvalues))

def partial_trace(rho,dims, keep):
    """Compute the partial trace of a density matrix rho over subsystem 'keep'."""
    d_a, d_b = dims
    tensor = np.reshape(rho, (d_a, d_b, d_a, d_b))

    if keep == "A":
        return np.trace(tensor, axis1=1, axis2=3)
    elif keep == "B":
        return np.trace(tensor, axis1=0, axis2=2)
    raise ValueError("keep must be 'A' or 'B'")

def mutual_information(rho, dims = (2,2)):
    """Calculate the mutual information I(A:B) = S(A) + S(B) - S(AB)."""
    rho_A = partial_trace(rho, dims, keep="A")
    rho_B = partial_trace(rho, dims, keep="B")
    return von_neumann_entropy(rho_A) + von_neumann_entropy(rho_B) - von_neumann_entropy(rho)