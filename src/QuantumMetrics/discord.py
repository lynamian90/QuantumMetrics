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

def projectors(theta, phi):
    """Orthogononal projectors onto the measurement basis
     $\{\\cos(\\theta)|0\\rangle +e^{i \\phi}\\sin(\\theta)|1\\rangle ,e^{-i \\phi}\\sin(\\theta)|0\\rangle-\\cos(\\theta)|1\\rangle \}$ """
    cos, sin = np.cos(theta), np.sin(theta)
    m1 = np.array([cos, np.exp(1j * phi) * sin])
    m2 = np.array([np.exp(-1j * phi) * sin, -cos])
    return np.array([np.outer(m1, m1.conj()), np.outer(m2, m2.conj())])

def conditional_entropy(rho, theta, phi, dims = (2, 2),measured = "B"):
  
    d_a, d_b = dims
    other = "A" if measured == "B" else "B"
    total = 0
    for projector in projectors(theta, phi):
        if measured == "B":
            operator = np.kron(np.eye(d_a), projector)
        else:
            operator = np.kron(projector, np.eye(d_b))
        post = operator @ rho @ operator

        #probability of outcome j
        p_j = np.real(np.trace(post))
        if p_j > 1e-12:
            rho_j = partial_trace(post / p_j, dims, keep=other)
            total += p_j * von_neumann_entropy(rho_j)
    return float(total)

