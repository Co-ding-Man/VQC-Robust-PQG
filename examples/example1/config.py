"""
System configuration for single-qubit robust pulse optimization.

This module defines all physical parameters and system configuration
for the robust pulse optimization example.
"""

import jax.numpy as jnp

from rpqg.core import ZERO_2x2, sx, sz
from rpqg.noise import lorentzian_multi_psd, normalize_psd

# =============================================================================
# Time Domain Configuration
# =============================================================================

Nt = 500  # Number of time steps
Tf = 50.0  # Total pulse duration (ns)
ts = jnp.linspace(0, Tf, Nt + 1, endpoint=True)  # Time grid: [0, Tf]

# =============================================================================
# Frequency Domain Configuration
# =============================================================================

w_0 = (2 * jnp.pi) / Tf  # Base angular frequency ≈ 20 MHz (2π/50ns)
Nw = 5000  # Number of frequency samples

# Frequency range for noise environment (0 to 10*w_0)
omega_min = 2e-2 * w_0  # Lower bound for normalization
omega_max = 10 * w_0  # Upper bound
ws_env = jnp.linspace(0, 10, Nw + 1, endpoint=True) * w_0  # Full frequency grid

# Region of Interest (ROI) for optimization
# Two frequency bands: [0, w_0] and [5.5*w_0, 6.5*w_0]
ws_intervals = jnp.array([[0 * w_0, 1 * w_0], [5.5 * w_0, 6.5 * w_0]])
starts = ws_intervals[:, 0]
ends = ws_intervals[:, 1]
mask = jnp.any((ws_env[None, :] >= starts[:, None]) & (ws_env[None, :] <= ends[:, None]), axis=0)
ws_roi = ws_env[mask]  # Frequency points in ROI

# =============================================================================
# Noise Power Spectral Density Configuration
# =============================================================================

# Lorentzian PSD parameters: (sigma, gamma, f0)
# Peak 1: centered at 0 Hz (quasi-static noise)
# Peak 2: centered at 6*w_0 (high-frequency noise)
LORENTZIAN_PARAMS = [
    {"sigma": 1.0, "gamma": 0.005, "f0": 0.0},  # Low-frequency peak
    {"sigma": 0.5, "gamma": 0.01, "f0": 6 * w_0},  # High-frequency peak
]

# Create and normalize the PSD
_noise_psd = lorentzian_multi_psd(LORENTZIAN_PARAMS)
noise_psd_normalized = normalize_psd(
    _noise_psd, freq_range=(omega_min, omega_max), method="trapz", num_points=100000
)

# Evaluate PSD at frequency grids
S_Vns_ws_roi = jnp.asarray([noise_psd_normalized(ws_roi)])  # For optimization
S_Vns_ws_env = jnp.asarray([noise_psd_normalized(ws_env)])  # For visualization

# =============================================================================
# Pulse Parameterization Configuration
# =============================================================================

N_BASIS = 3  # Number of Fourier basis functions (sin + cos pairs)
N_PARAMS = 2 * N_BASIS + 1  # Total parameters: DC + 3 sin amplitudes + 3 phases

# Initial parameters from literature (for quasi-static noise)
PARAMS_INIT = jnp.array([-0.328, -1.014, -1.195, -0.304, -0.003, -0.003, -0.008])

# =============================================================================
# System Dynamics Configuration (for Filter Function calculation)
# =============================================================================

# Hamiltonians
H0 = ZERO_2x2  # Drift Hamiltonian (zero for this example)
Hcs = jnp.asarray([sx / 2.0])  # Control Hamiltonian: σx/2
Vns = jnp.asarray([sz / 2.0])  # Noise Hamiltonian: σz/2 (dephasing)
P = jnp.array([[1.0, 0], [0, 1.0]], dtype=complex)  # Projection operator

# Dynamics configuration dictionary for ROI (Region of Interest)
# Uses unified naming convention (without underscore prefix)
DYNAMICS_CONFIG_ROI = {
    "dim": 2,  # System dimension (single qubit)
    "ts": ts,  # Time grid
    "ws": ws_roi,  # Frequency grid (ROI)
    "H0": H0,  # Drift Hamiltonian
    "Hcs": Hcs,  # Control Hamiltonians
    "Vns": Vns,  # Noise Hamiltonians
    "P": P,  # Projection operator
}

# Dynamics configuration for full environment (visualization)
DYNAMICS_CONFIG_ENV = {
    "dim": 2,
    "ts": ts,
    "dts": jnp.diff(ts),
    "ws": ws_env,
    "H0": H0,
    "Hcs": Hcs,
    "Vns": Vns,
    "P": jnp.array([[1.0, 0], [0, 1.0]], dtype=complex),  # Projector for |0⟩
}

# =============================================================================
# Optimization Hyperparameters
# =============================================================================

ALPHA = 1e-4  # Smoothness penalty weight
BETA = 1e-4  # Amplitude penalty weight
GAMMA = 3e-2  # Robustness weight

# Default target pulse area
TARGET_AREA = jnp.pi  # π-pulse

# Learning rate configuration
LR_INIT = 1e-3  # Initial learning rate
LR_DECAY = 0.999  # Exponential decay rate
LR_TRANSITION = 800  # Transition steps for decay

# =============================================================================
# Convenience Functions
# =============================================================================


def get_time_steps():
    """Return time step sizes."""
    return jnp.diff(ts)


def get_freq_steps_roi():
    """Return frequency step sizes for ROI."""
    return jnp.diff(ws_roi)


def get_freq_steps_env():
    """Return frequency step sizes for full environment."""
    return jnp.diff(ws_env)


# =============================================================================
# Display Configuration Summary
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Single-Qubit Robust Pulse Optimization Configuration")
    print("=" * 60)
    print("\n[Time Domain]")
    print(f"  Pulse duration: {Tf} ns")
    print(f"  Time steps: {Nt}")
    print(f"  dt: {Tf / Nt:.3f} ns")

    print("\n[Frequency Domain]")
    print(f"  Base frequency ω₀: {w_0:.4f} rad/ns = {w_0 / (2 * jnp.pi) * 1000:.2f} MHz")
    print(f"  Frequency samples: {Nw}")
    print(f"  ROI frequency points: {len(ws_roi)}")

    print("\n[Noise PSD]")
    for i, p in enumerate(LORENTZIAN_PARAMS):
        print(f"  Peak {i + 1}: σ={p['sigma']}, γ={p['gamma']}, f₀={p['f0']:.4f} rad/ns")

    print("\n[Pulse Parameterization]")
    print(f"  Fourier basis functions: {N_BASIS}")
    print(f"  Total parameters: {N_PARAMS}")

    print("\n[Optimization]")
    print(f"  Smoothness weight α: {ALPHA}")
    print(f"  Amplitude weight β: {BETA}")
    print(f"  Robustness weight γ: {GAMMA}")
    print("=" * 60)
