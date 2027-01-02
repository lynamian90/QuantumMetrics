"""Error-handling tests for quantum_discord().

Run with:  python -m pytest tests/qd_error_tests.py -v
"""
import sys

import numpy as np
import pytest

from QuantumMetrics import quantum_discord

# Module where quantum_discord is defined (needed to patch its helpers)
MODULE = sys.modules[quantum_discord.__module__]

VALID = np.eye(4) / 4


def with_entries(entries, base=VALID):
    """Copy of `base` with some entries replaced: {(row, col): value}."""
    rho = np.array(base, dtype=complex)
    for index, value in entries.items():
        rho[index] = value
    return rho


# ---------- Invalid input should raise ValueError ----------

@pytest.mark.parametrize("measured", ["C", "a", "b", "AB", "", None, 0])
def test_invalid_measured(measured):
    with pytest.raises(ValueError, match="measured must be"):
        quantum_discord(VALID, measured=measured)


@pytest.mark.parametrize("rho", [
    1.0,                                   # scalar
    np.ones(4) / 4,                        # vector (e.g. a ket)
    np.eye(2) / 2,                         # too small
    np.eye(8) / 8,                         # too large
    np.ones((4, 2)) / 4,                   # not square
    np.eye(4).reshape(1, 4, 4) / 4,        # extra dimension
], ids=["scalar", "vector", "2x2", "8x8", "4x2", "3d"])
def test_wrong_shape(rho):
    with pytest.raises(ValueError, match="must be a 4x4 matrix"):
        quantum_discord(rho)


@pytest.mark.parametrize("dims, measured", [
    ((2, 3), "B"),
    ((3, 2), "A"),
    ((4, 1), "B"),
])
def test_measured_subsystem_not_qubit(dims, measured):
    d = dims[0] * dims[1]
    with pytest.raises(ValueError, match="must be a qubit"):
        quantum_discord(np.eye(d) / d, dims=dims, measured=measured)


@pytest.mark.parametrize("rho", [
    with_entries({(0, 1): 0.1}),                      # one-sided entry
    with_entries({(0, 1): 0.1j, (1, 0): 0.1j}),       # not conjugated
    with_entries({(0, 0): 0.25 + 0.1j}),              # complex diagonal
], ids=["asymmetric", "no-conjugate", "complex-diagonal"])
def test_not_hermitian(rho):
    with pytest.raises(ValueError, match="Hermitian"):
        quantum_discord(rho)


@pytest.mark.parametrize("rho", [
    np.zeros((4, 4)),
    np.eye(4),                          # trace 4
    -np.eye(4) / 4,                     # trace -1
    VALID * (1 + 1e-3),                 # slightly too large
], ids=["zero", "trace-4", "trace-minus-1", "trace-1.001"])
def test_wrong_trace(rho):
    with pytest.raises(ValueError, match="trace 1"):
        quantum_discord(rho)


@pytest.mark.parametrize("rho", [
    np.diag([0.5, 0.5, 0.5, -0.5]),
    np.diag([1 + 1e-6, 0, 0, -1e-6]),                 # just past tolerance
    with_entries({(0, 3): 0.5, (3, 0): 0.5}),         # coherence too large
], ids=["negative-diagonal", "slightly-negative", "large-coherence"])
def test_not_positive_semidefinite(rho):
    with pytest.raises(ValueError, match="positive semidefinite"):
        quantum_discord(rho)


def test_non_numeric_input():
    with pytest.raises(TypeError):
        quantum_discord(np.full((4, 4), "a"))


# ---------- Rounding noise within tolerance should be accepted ----------

@pytest.mark.parametrize("rho", [
    with_entries({(0, 1): 1e-10}),                    # tiny asymmetry
    VALID * (1 + 1e-7),                               # tiny trace error
    np.diag([1 + 5e-10, 0, 0, -5e-10]),               # tiny negative eigenvalue
], ids=["hermiticity", "trace", "positivity"])
def test_tolerates_rounding_noise(rho):
    assert quantum_discord(rho) == pytest.approx(0, abs=1e-5)


def test_accepts_nested_list():
    assert quantum_discord(VALID.tolist()) == pytest.approx(0, abs=1e-8)


# ---------- Negative-discord safety check ----------

def fake_helpers(monkeypatch, discord):
    """Replace the helpers so the computed discord equals `discord`."""
    monkeypatch.setattr(MODULE, "conditional_entropy", lambda *a, **k: 0.0)
    monkeypatch.setattr(MODULE, "von_neumann_entropy", lambda *a, **k: 0.0)
    monkeypatch.setattr(MODULE, "mutual_information", lambda *a, **k: discord)


def test_negative_discord_raises(monkeypatch):
    fake_helpers(monkeypatch, -0.1)
    with pytest.raises(RuntimeError, match="Negative discord"):
        quantum_discord(VALID)


def test_tiny_negative_discord_is_clipped(monkeypatch):
    fake_helpers(monkeypatch, -1e-10)
    assert quantum_discord(VALID) == 0.0


# ---------- Non-finite entries and bad dims ----------

@pytest.mark.parametrize("rho", [
    with_entries({(0, 1): np.nan, (1, 0): np.nan}),
    with_entries({(0, 0): np.inf}),
    with_entries({(0, 3): np.inf, (3, 0): np.inf}),
], ids=["nan", "inf-diagonal", "inf-off-diagonal"])
def test_non_finite(rho):
    with pytest.raises(ValueError, match="finite"):
        quantum_discord(rho)


@pytest.mark.parametrize("dims", [(4,), (2, 2, 2)], ids=["too-short", "too-long"])
def test_wrong_dims_length(dims):
    with pytest.raises(ValueError, match="exactly two"):
        quantum_discord(VALID, dims=dims)

