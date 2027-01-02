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
    """Orthogononal projectors onto the measurement basis defined by angles theta and phi."""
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

def quantum_discord(rho, dims = (2, 2), measured = "B"):
    
    rho = np.asarray(rho)

    if len(dims) != 2:
        raise ValueError("dims must have exactly two entries")
    if not np.all(np.isfinite(rho)):
        raise ValueError("rho must contain only finite values")
    if measured not in ["A", "B"]:
        raise ValueError("measured must be 'A' or 'B'")
    d = dims[0] * dims[1]
    if rho.shape != (d, d):
        raise ValueError(f"rho must be a {d}x{d} matrix for dims={dims}")
    if dims[0 if measured == "A" else 1] != 2:
        raise ValueError("The measured subsystem must be a qubit (dimension 2)")
    if not np.allclose(rho, rho.conj().T):
        raise ValueError("rho must be Hermitian")
    if not np.isclose(np.trace(rho).real, 1):
        raise ValueError("rho must have trace 1")
    if np.linalg.eigvalsh(rho).min() < -1e-9:
        raise ValueError("rho must be positive semidefinite")

    def objective(params):
        return conditional_entropy(rho, params[0], params[1], dims=dims, measured=measured)

    grid = [(theta, phi) 
            for theta in np.linspace(0, np.pi / 2, 19)
            for phi in np.linspace(0,2*np.pi, 37, endpoint=False)]
    
    starts = sorted(grid, key = objective)[:5]
    best = min(objective(x) for x in starts)

    for start in starts:
        result = minimize(objective, 
                          x0=start, 
                          method="Nelder-Mead", 
                          options = {"xatol":1e-9,"fatol":1e-12})
        
        best = min(best, result.fun)

    unmeasured = "A" if measured == "B" else "B"
    s_unmeasured = von_neumann_entropy(partial_trace(rho, dims, keep=unmeasured))
    classical_corr = s_unmeasured - best
    discord = mutual_information(rho, dims) - classical_corr

    if discord < -1e-8:
        raise RuntimeError(f"Negative discord ({discord}): check the calculation")
    
    return float(max(discord, 0))