import numpy as np
import pytest
from QuantumMetrics import quantum_discord

def dm(psi):
    psi = np.asarray(psi, dtype=complex)
    psi = psi / np.linalg.norm(psi)
    return np.outer(psi, psi.conj())

BELL = dm([1, 0, 0, 1])

def test_product_state_is_zero():
    assert quantum_discord(dm([1, 0, 0, 0])) == pytest.approx(0, abs=1e-6)

def test_classical_mixture_is_zero():
    rho = np.diag([0.5, 0, 0, 0.5])
    assert quantum_discord(rho) == pytest.approx(0, abs=1e-6)

def test_bell_state_is_one():
    assert quantum_discord(BELL) == pytest.approx(1, abs=1e-6)

def test_pure_state_equals_entanglement_entropy():
    p = 0.2
    rho = dm([np.sqrt(p), 0, 0, np.sqrt(1 - p)])
    expected = -p*np.log2(p) - (1 - p)*np.log2(1 - p)
    assert quantum_discord(rho) == pytest.approx(expected, abs=1e-6)

def test_measured_side_matters():
    plus = np.array([1, 1]) / np.sqrt(2)
    rho = 0.5*dm([1, 0, 0, 0]) + 0.5*dm(np.kron(plus, [0, 1]))
    assert quantum_discord(rho, measured="B") == pytest.approx(0, abs=1e-6)
    assert quantum_discord(rho, measured="A") > 0.1

@pytest.mark.parametrize("z", [0.1, 1/3, 0.5, 0.9])
def test_werner_state(z):
    rho = z*BELL + (1 - z)*np.eye(4)/4
    expected = ((1 - z)/4*np.log2(1 - z)
                - (1 + z)/2*np.log2(1 + z)
                + (1 + 3*z)/4*np.log2(1 + 3*z))
    assert quantum_discord(rho) == pytest.approx(expected, abs=1e-6)


PHI_P, PHI_M = dm([1, 0, 0, 1]), dm([1, 0, 0, -1])
PSI_M = dm([0, 1, -1, 0])
PLUS = np.array([1, 1]) / np.sqrt(2)
ASYM = 0.5*dm([1, 0, 0, 0]) + 0.5*dm(np.kron(PLUS, [0, 1]))

X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])
BELL_DIAG = (np.eye(4) + 0.3*np.kron(X, X)
             - 0.2*np.kron(Y, Y) + 0.1*np.kron(Z, Z)) / 4

CASES = [
    (PSI_M, "B", 1.0),
    (dm([0, np.sqrt(0.9), np.sqrt(0.1), 0]), "B", 0.468996),
    (0.7*PSI_M + 0.3*np.eye(4)/4, "B", 0.484031),
    (0.75*PHI_P + 0.25*PHI_M, "B", 0.188722),
    (BELL_DIAG, "B", 0.030366),
    (np.kron(np.diag([0.7, 0.3]), np.diag([0.6, 0.4])), "B", 0.0),
    (ASYM, "A", 0.201752),
]

@pytest.mark.parametrize("rho, side, expected", CASES)
def test_known_discord(rho, side, expected):
    result = quantum_discord(rho, measured=side)
    assert result == pytest.approx(expected, abs=1e-5)