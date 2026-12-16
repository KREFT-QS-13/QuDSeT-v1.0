import json
import os, glob
import re
import numpy as np
import h5py
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from sklearn.preprocessing import RobustScaler
from itertools import combinations
from pathlib import Path
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from qdarts.experiment import Experiment
from qdarts.plotting import get_CSD_data

import torch

# Physical constants
e = 1.602176634e-19  # Coulomb (elementary charge)
meV = 1.602176634e-22  # Joule (milli-electron-volt = e * 1e-3)

# Energy conversion factor
E_CONV_FACTOR = (e**2) / (2.0 * meV)  # C^2 / (J/meV)

# Raw sensor/CSD grids in data.npz and HDF5 /signal_raw (not PNGs).
SIGNAL_NPZ_KEY = "signal_raw"


def _signal_cuts(arr: np.ndarray) -> np.ndarray:
    """(1, B, H, W) or (B, H, W) → (B, H, W) float32."""
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim == 4 and a.shape[0] == 1:
        return a[0]
    if a.ndim != 3:
        raise ValueError(f"signal_raw must be (B, H, W) or (1, B, H, W); got {a.shape}")
    return a


def load_cut_images(
    signal_raw: np.ndarray,
    img_size: int | tuple[int, int] | list[int] | None = None,
    supersample: int = 1,
) -> np.ndarray:
    """Raw cuts → model input ``(B, 1, H, W)`` (area-downsample, per-cut normalize, optional resize).

    This is the sole training/eval preprocess for CSD grids. Do not feed PNG/[0, 1]
    tensors into the model — always start from ``signal_raw``.
    """
    sig = _signal_cuts(signal_raw)
    S = int(supersample)
    if S == 1:
        canon = sig
    else:
        *lead, H, W = sig.shape
        if H % S != 0 or W % S != 0:
            raise ValueError(f"Spatial dims ({H}, {W}) must be divisible by supersample S={S}")
        canon = (
            sig.reshape(*lead, H // S, S, W // S, S)
            .mean(axis=(-3, -1))
            .astype(np.float32)
        )
    out = np.stack([_normalize_cut(c) for c in canon], axis=0)[:, None]
    if img_size is not None:
        out = apply_img_resize(torch.from_numpy(out), img_size).numpy()
    return out


def _normalize_cut(x: np.ndarray, clip: float = 5.0) -> np.ndarray:
    """Per-cut robust normalization (training + every forward pass)."""
    x = np.asarray(x, dtype=np.float32)
    p1, p50, p99 = np.percentile(x, [1.0, 50.0, 99.0])
    spread = p99 - p1
    scale = np.abs([p1, p50, p99]).max()
    if spread <= 1e-6 * max(scale, 1e-30):
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - p50) / spread, -clip, clip).astype(np.float32)


def prepare_model_images(
    signal_raw: np.ndarray,
    *,
    img_size: int | tuple[int, int] | list[int] | None = None,
    num_cuts: int | None = None,
    supersample: int = 1,
) -> torch.Tensor:
    """``signal_raw`` → training-equivalent model tensor ``(B, 1, H, W)``.

    Shared by training datasets, ``evaluate_checkpoint``, and single-sample
    inference. Cut-mask occlusion is applied by the caller/dataset (cached).
    """
    sig = _signal_cuts(signal_raw)
    if num_cuts is not None:
        sig = sig[: int(num_cuts)]
    return torch.from_numpy(
        load_cut_images(sig, img_size=img_size, supersample=supersample)
    )


def load_folder_cut_images(
    npz_path: str,
    num_cuts: int | None = None,
    img_size: int | tuple[int, int] | list[int] | None = None,
) -> np.ndarray:
    """Load model inputs for one datapoint from ``signal_raw`` in ``data.npz``.

    Returns ``(B, 1, H, W)`` float32 via ``load_cut_images`` (same as training).
    PNGs are display-only and are never used as model input.
    """
    with np.load(npz_path) as data:
        if SIGNAL_NPZ_KEY not in data:
            raise KeyError(
                f"{npz_path} has no {SIGNAL_NPZ_KEY!r}; "
                "model inputs require raw signal grids (re-generate / re-prepack the dataset)."
            )
        return prepare_model_images(
            data[SIGNAL_NPZ_KEY], num_cuts=num_cuts, img_size=img_size,
        ).numpy()


def _metadata_npz_keys(npz_path: str) -> list[str]:
    """NPZ keys for context/targets (excludes the large signal array)."""
    with np.load(npz_path) as data:
        return [k for k in data.keys() if k != SIGNAL_NPZ_KEY]


def _jitter(x, s, rng):
    """Multiplicative Gaussian white noise, relative scale `s`, clamped to non-negative."""
    if s <= 0:
        return x
    return np.maximum(0.0, x * (1.0 + rng.normal(0.0, s, size=x.shape)))


class QuantumDotModel:
    """
        Initializes the random quantum dot model.

        Parameters
        ----------
        Nd : int
            The total number of quantum dots in the system (e.g., 4 for a
            3-dot system + 1 sensor).
        Ng : int
            The total number of gates in the system. This is typically
            equal to Nd, as each dot has at least one plunger gate.
        params : dict[str, float]
            A dictionary of hyperparameters used to control the statistical
            generation of the device geometry and capacitances.
        """

    def __init__(self, Ndots: int, Ngates: int, params: dict[str, float]):
        self.Ndots = Ndots
        self.Ngates = Ngates
        self.params = params

    def _generate_dot_distances_2d_batch(
        self, 
        Nconfigurations: int = 10000,
        batch_size: int = 12000, 
        base_geometry: np.ndarray = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generates 2D coordinates for Nd dots in batches, ensuring minimum separation.
        
        Parameters
        ----------
        Nconfigurations : int
            Total number of valid geometries to generate
        batch_size : int
            Number of geometries to generate per batch (should be >= Nconfigurations
            to account for some invalid geometries)
        base_geometry : np.ndarray, optional
            Base positions array of shape (Nd, 2). If provided, adds variability
            around these positions instead of generating randomly.
        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            A tuple containing:
            1. dot_distances: The (Nconfigurations, Nd, Nd) Euclidean distance matrices
            2. coords: The (Nconfigurations, Nd, 2) array of (x, y) coordinates
        """
        Nd = self.Ndots
        d_mean = self.params.get("d_mean_nm", 100.0) * 1e-9
        d_std = self.params.get("d_std_nm", 20.0) * 1e-9
        d_min = self.params.get("d_min_nm", 60.0) * 1e-9
        geometry_noise_std = self.params.get("geometry_noise_std_nm", 5.0) * 1e-9
        # Pre-allocate output arrays
        all_coords = np.zeros((Nconfigurations, Nd, 2))
        all_distances = np.zeros((Nconfigurations, Nd, Nd))
        n_collected = 0
        
        # Keep generating batches until we have enough valid geometries
        while n_collected < Nconfigurations:
            # Generate a batch
            coords = np.zeros((batch_size, Nd, 2))
            if base_geometry is not None:
                # Use base geometry with added variability
                base_geom_array = np.asarray(base_geometry)
                if base_geom_array.shape != (Nd, 2):
                    raise ValueError(f"base_geometry must have shape (Nd, 2) = ({Nd}, 2), got {base_geom_array.shape}")
                
                # Broadcast base_geometry to batch_size and add Gaussian noise
                # Shape: (batch_size, Nd, 2)
                coords = base_geom_array[np.newaxis, :, :] + np.random.normal(
                    0.0, 
                    geometry_noise_std, 
                    size=(batch_size, Nd, 2)
                )
            else:
                # Original random generation code
                # Pre-generate all random samples for this batch
                anchors = []
                distances = np.zeros((batch_size, Nd - 1))
                angles = np.zeros((batch_size, Nd - 1))
                
                for i in range(1, Nd):
                    anchor_choices = np.random.randint(0, i, size=batch_size)
                    anchors.append(anchor_choices)
                    
                    distances[:, i-1] = np.maximum(
                        d_min, 
                        np.random.normal(d_mean, d_std, size=batch_size)
                    )
                    angles[:, i-1] = np.random.uniform(0, 2 * np.pi, size=batch_size)
                
                # Build coordinates sequentially but vectorized across batch
                for i in range(1, Nd):
                    anchor_idx = anchors[i-1]
                    d = distances[:, i-1]
                    theta = angles[:, i-1]
                    
                    anchor_coords = coords[np.arange(batch_size), anchor_idx]
                    offsets = np.column_stack([
                        d * np.cos(theta),
                        d * np.sin(theta)
                    ])
                    coords[:, i] = anchor_coords + offsets
            
            
            # Vectorized distance checking
            coords_expanded_i = coords[:, :, np.newaxis, :]  # (batch_size, Nd, 1, 2)
            coords_expanded_j = coords[:, np.newaxis, :, :]  # (batch_size, 1, Nd, 2)
            
            diff = coords_expanded_i - coords_expanded_j  # (batch_size, Nd, Nd, 2)
            pairwise_distances = np.linalg.norm(diff, axis=-1)  # (batch_size, Nd, Nd)
            
            # Check validity
            identity_mask = np.eye(Nd, dtype=bool)
            valid_pairs = pairwise_distances >= d_min
            valid_pairs[:, identity_mask] = True  # Ignore diagonal
            
            geometry_valid = np.all(valid_pairs, axis=(1, 2))  # (batch_size,)
            
            # Keep only valid geometries and fill pre-allocated arrays
            valid_coords = coords[geometry_valid]
            valid_distances = pairwise_distances[geometry_valid]
            n_valid = np.sum(geometry_valid)
            
            if n_valid > 0:
                n_needed = Nconfigurations - n_collected
                n_to_take = min(n_needed, n_valid)
                
                # Fill pre-allocated arrays directly (no appending/concatenation)
                all_coords[n_collected:n_collected + n_to_take] = valid_coords[:n_to_take]
                all_distances[n_collected:n_collected + n_to_take] = valid_distances[:n_to_take]
                n_collected += n_to_take
        
        return all_distances, all_coords


    def _generate_from_physics_batch(
        self, 
        dot_distances_batch: np.ndarray
    ) -> dict[str, np.ndarray]:
        """
        Vectorized version: Samples random device parameters for a batch of geometries.
        
        Parameters
        ----------
        dot_distances_batch : np.ndarray
            Shape (batch_size, Nd, Nd) - batch of distance matrices
            
        Returns
        -------
        dict[str, np.ndarray]
            Dictionary containing all capacitance matrices and derived quantities:
            - 'C_tilde_DG': (batch_size, Nd, Ng)
            - 'C_DG': (batch_size, Nd, Ng)
            - 'C_m': (batch_size, Nd, Nd)
            - 'C_DD': (batch_size, Nd, Nd)
            - 'C_DD_inv': (batch_size, Nd, Nd)
            - 'E_matrix_meV': (batch_size, Nd, Nd)
            - 'Ec_meV': (batch_size, Nd)
            - 'C_tilde_DD': (batch_size, Nd, Nd)
            - 'tc_meV': (batch_size, Nd, Nd)
            - 'alpha': (batch_size, Nd, Ng)
        """
        batch_size, Nd, _ = dot_distances_batch.shape
        Ng = self.Ngates
        d_nn_proxy = self.params.get("d_mean_nm", 100.0) * 1e-9

        mn = self.params.get("measurement_noise", {})
        s_C = mn.get("sigma_rel_C", 0.0)
        s_tc = mn.get("sigma_rel_tc", 0.0)
        s_Ec = mn.get("sigma_rel_Ec", 0.0)
        rng = np.random
        
        # Get sensor indices from params (only used if within array bounds)
        sensor_idx = self.params.get("sensor_idx", Nd - 1)
        sensor_gate_idx = self.params.get("sensor_gate_idx", Nd - 1)
        has_sensor = (sensor_idx < Nd and sensor_gate_idx < Ng)
        Ndots = Nd - 1 if has_sensor else Nd
        
        # --- 1. Model Gate Capacitance (C_tilde_DG) ---
        C_tilde_DG = np.zeros((batch_size, Nd, Ng))
        
        # Diagonal elements: Dot_i to its own Gate_i
        # For diagonal, d_nm = 0, so geometric factor = 50/sqrt(50^2 + 0^2) = 1
        diag_base_values = np.random.normal(
            self.params["C_dg_diag_mean"],
            self.params["C_dg_diag_std"],
            size=(batch_size, Nd)
        )
     
        diag_base_values = np.maximum(0.0, diag_base_values)
        diag_base_values = _jitter(diag_base_values, s_C, rng)

        # Set diagonal elements (geometric factor = 1 for d_nm = 0)
        for i in range(Nd):
            C_tilde_DG[:, i, i] = diag_base_values[:, i]
        
        # Cross-talk elements: Dot_i to Gate_j (where i != j).
        # C_DG[i, j] is a geometry-scaled copy of the dot's OWN gate cap
        # C_DG[i, i]: C_DG[i, j] = C_DG[i, i] * geometric_factor(d_ij), plus only
        # the small measurement jitter. Because geometric_factor < 1 for any
        # d_ij > 0, the own-gate lever arm stays the largest in the row by
        # construction (no wide independent draw that could overshoot the diagonal).
        for i in range(Nd):
            for j in range(Ng):
                if i != j:
                    # Use distance from dot i to dot j as proxy for dot-gate distance
                    dist_ij_nm = dot_distances_batch[:, i, j] * 1e9  # Convert to nanometers
                    # Geometric model: (decay^2 / (decay^2 + d_nm^2))^1.5
                    geometric_factor = (self.params["geometric_decay_nm"]**2 / (self.params["geometric_decay_nm"]**2 + dist_ij_nm**2))**1.5
                    # Deterministic scaled copy of this device's own-gate cap
                    C_tilde_DG[:, i, j] = _jitter(diag_base_values[:, i] * geometric_factor, s_C, rng)
        
        # --- 2. Enforce Sensor Constraints (only if sensor indices are valid) ---
        if has_sensor:
            # Set qubit-sensor gate capacitances to zero
            for i in range(sensor_idx):  # All qubit dots (indices < sensor_idx)
                C_tilde_DG[:, i, sensor_gate_idx] = 0.0
            
            # Set sensor dot to all gates (except its own) to zero
            if "C_dg_sensor_gate_mean" in self.params:
                C_tilde_DG[:, sensor_idx, :] = 0.0
                sensor_gate_std = self.params.get("C_dg_sensor_gate_std", 0.0)
                C_tilde_DG[:, sensor_idx, sensor_gate_idx] = np.maximum(0.0, np.random.normal(
                    self.params["C_dg_sensor_gate_mean"], sensor_gate_std, size=batch_size
                ))
            elif "C_dg_sensor_gate_fixed" in self.params:
                C_tilde_DG[:, sensor_idx, :] = 0.0
                C_tilde_DG[:, sensor_idx, sensor_gate_idx] = self.params["C_dg_sensor_gate_fixed"]
        
        C_DG = C_tilde_DG.copy()
        
        # --- 3. Model Dot-Dot Mutual Capacitance (C_m) ---
        C_m = np.zeros((batch_size, Nd, Nd))
        # Use new parameter names: Cm_qq and Cm_sq
        C_m_qq_mean = self.params.get("Cm_qq_mean", 8e-18)
        C_m_qq_std = self.params.get("Cm_qq_std", 3e-18)
        C_m_sq_mean = self.params.get("Cm_sq_mean", 1.5e-18)
        C_m_sq_std = self.params.get("Cm_sq_std", 0.3e-18)
        
        # Vectorized computation for all pairs (i, j) where i < j
        for i in range(Nd):
            for j in range(i + 1, Nd):
                dist_ij = dot_distances_batch[:, i, j]  # (batch_size,) in meters

                if i < sensor_idx and j < sensor_idx:
                    # Quantum-quantum dot coupling (screened Coulomb: same 1/d^3 falloff as sensor-qubit)
                    mean = C_m_qq_mean * (d_nn_proxy / dist_ij) ** 3  # (batch_size,) in Farads
                    std_dev = C_m_qq_std * (d_nn_proxy / dist_ij) ** 3  # (batch_size,) in Farads
                else:
                    # Sensor-quantum dot coupling (one of i or j is sensor)
                    mean = C_m_sq_mean*(d_nn_proxy / dist_ij)**3  # (batch_size,) in Farads
                    std_dev = C_m_sq_std * (d_nn_proxy / dist_ij)**3 # (batch_size,) in Farads
                
                values = _jitter(np.maximum(0.0, np.random.normal(mean, std_dev)), s_C, rng)
                C_m[:, i, j] = values
                C_m[:, j, i] = values


        # --- 4. Build the Full C_DD Matrix (Maxwell Matrix) ---
        # Use new parameter names: C0_q for qubit dots, C0_s for sensor dot
        C0_q_mean = self.params.get("C0_q_mean", 8e-18)
        C0_q_std = self.params.get("C0_q_std", 2e-18)
        C0_s_mean = self.params.get("C0_s_mean", 30e-18)
        C0_s_std = self.params.get("C0_s_std", 1e-18)
        
        # Generate substrate capacitance for each dot in each geometry
        C_d0 = np.zeros((batch_size, Nd))
        if has_sensor:
            # Generate for qubit dots
            for i in range(sensor_idx):
                C_d0[:, i] = _jitter(np.maximum(0.0, np.random.normal(C0_q_mean, C0_q_std, size=batch_size)), s_C, rng)
            # Generate for sensor dot (kept clean as a reference, per spec)
            C_d0[:, sensor_idx] = np.maximum(0.0, np.random.normal(C0_s_mean, C0_s_std, size=batch_size))
        else:
            # No sensor: all dots use qubit parameters
            for i in range(Nd):
                C_d0[:, i] = _jitter(np.maximum(0.0, np.random.normal(C0_q_mean, C0_q_std, size=batch_size)), s_C, rng)
        print(C_d0)
        # --- 4. Build the Full C_DD Matrix (Maxwell Matrix) ---
        C_DD = np.zeros((batch_size, Nd, Nd))
        C_cap_to_all_gates = np.sum(C_DG, axis=2)  # (batch_size, Nd)

        # Diagonal: sum of all gate capacitances + sum of mutual capacitances
        for i in range(Nd):
            C_DD[:, i, i] = C_cap_to_all_gates[:, i] + np.sum(C_m[:, i, :], axis=1) + C_d0[:, i]
        
        # Off-diagonal: negative mutual capacitances
        for i in range(Nd):
            for j in range(i + 1, Nd):
                C_DD[:, i, j] = -C_m[:, i, j]
                C_DD[:, j, i] = -C_m[:, i, j]
        

        # Fix sensor dot's self-capacitance (diagonal element) if specified
        if has_sensor and "C_DD_sensor_diag_fixed" in self.params:
            C_DD[:, sensor_idx, sensor_idx] = self.params["C_DD_sensor_diag_fixed"]

        # --- 5. Derive C_DD_inv and E_matrix (vectorized matrix inversion) ---
        C_DD_inv = np.zeros_like(C_DD)
        E_matrix_meV = np.zeros_like(C_DD)
        Ec_meV = np.zeros((batch_size, Nd))
        
        # Invert each matrix in the batch
        for b in range(batch_size):
            C_DD_inv[b] = np.linalg.inv(C_DD[b])
            E_matrix_meV[b] = E_CONV_FACTOR * C_DD_inv[b]
            Ec_meV[b] = np.diag(E_matrix_meV[b])

        if s_Ec > 0:
            Ec_meV = _jitter(Ec_meV, s_Ec, rng)

        # --- 6. Derive Canonical C_tilde_DD ---
        C_tilde_DD = C_m.copy()
        for i in range(Nd):
            C_tilde_DD[:, i, i] = C_d0[:, i]
        print(C_tilde_DD)
        # --- 7. Derive Tunnel Couplings (tc) with new formula ---
        # New formula: tc = tc_max * exp(-att_per_nm * (d - d_min))
        tc_meV = np.zeros((batch_size, Nd, Nd))
        tc_max = self.params.get("tc_max_meV", 1.0)
        att_per_nm = self.params.get("att_per_nm", 0.05)
        d_dot_nm = self.params.get("d_dot_nm", self.params.get("d_min_nm", 50.0)/2)

        for i in range(Ndots):
            for j in range(i + 1, Ndots):
                # Get distance between dots in nanometers
                dist_ij_nm = dot_distances_batch[:, i, j] * 1e9  # (batch_size,) in nanometers
                
                # New formula: tc = tc_max * exp(-att_per_nm * (d - d_min))
                tc_values = tc_max * np.exp(-att_per_nm * (dist_ij_nm - 2*d_dot_nm))
                tc_values = _jitter(tc_values, s_tc, rng)

                # Ensure non-negative (tc_max only sets the value at d=2*d_dot_nm, not a hard cap)
                tc_values = np.maximum(0.0, tc_values)

                tc_meV[:, i, j] = tc_values
                tc_meV[:, j, i] = tc_values  # Symmetric
        
        for b in range(batch_size):
            if np.any(tc_meV[b, :, :] > 0.4):
                for i in range(Ndots):
                    for j in range(i + 1, Ndots):
                        if tc_meV[b, i, j] > 0.4:
                            print(f"i={i}, j={j}, dist_ij_nm={dot_distances_batch[b, i, j] * 1e9}, tc_value={tc_meV[b, i, j]}")
        
        # --- 8. Derive Alpha (vectorized matrix multiplication) ---
        # alpha = C_DD_inv @ C_DG for each batch element
        alpha = np.zeros((batch_size, Nd, Ng))
        for b in range(batch_size):
            alpha[b] = C_DD_inv[b] @ C_DG[b]
        
        return {
            'C_tilde_DG': C_tilde_DG,
            'C_DG': C_DG,
            'C_m': C_m,
            'C_DD': C_DD,
            'C_DD_inv': C_DD_inv,
            'E_matrix_meV': E_matrix_meV,
            'Ec_meV': Ec_meV,
            'C_tilde_DD': C_tilde_DD,
            'tc_meV': tc_meV,
            'alpha': alpha,
            'dot_distances_batch': dot_distances_batch
        }

def get_virtual_gate_transitions( 
    alpha: np.ndarray,
    Nd: int,
    C_DD_inv: np.ndarray,
    base_charge_state: np.ndarray = None,
) -> np.ndarray:
    """Return gate-voltage vectors that realise 0→1 transitions per dot."""
    if base_charge_state is None:
        base_charge_state = np.zeros( Nd, dtype=int)
    else:
        base_charge_state = np.asarray(base_charge_state)
        if len(base_charge_state) != Nd:
            raise ValueError("base_charge_state must match the number of dots.")

    try:
        alpha_inv = np.linalg.inv(alpha)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Alpha matrix is singular; transitions are undefined.") from exc

    transition_voltages = np.zeros((Nd, Nd))
    for i in range(Nd):
        v_i_full = alpha_inv[:, i]
        term1_V = -e * (C_DD_inv[i, :] @ base_charge_state)
        term2_V = -(e / 2.0) * C_DD_inv[i, i]
        V_i_scalar = term1_V + term2_V
        transition_voltages[i] = v_i_full * V_i_scalar

    return transition_voltages

def get_coulomb_diamond_sizes(C_DG: np.ndarray):
    """
    Calculate coulomb diamond sizes for each gate.
    
    For each gate j, the diamond size is calculated using the lever arm
    of the primary dot (dot j) to that gate.
    """
    return e/np.diag(C_DG)

def load_config(config_path: str) -> dict:
    """Load configuration from JSON file."""
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config


def config_to_params(config: dict) -> dict:
    """Convert JSON config to params dictionary for QuantumDotModel."""
    params = {}
    
    # System configuration
    params['Ndots'] = config['system']['Ndots']
    params['Ngates'] = config['system']['Ngates']
    
    # Geometry parameters
    params.update(config['geometry'])
    
    # Sensor configuration
    params.update(config['sensor_config'])
    
    # Parasitic capacitance
    params.update(config['parasitic_capacitance'])
    
    # Mutual capacitance
    params.update(config['mutual_capacitance'])
    
    # Gate capacitance
    params.update(config['gate_capacitance'])
    
    # Tunnel coupling
    params.update(config['tunnel_coupling'])

    # Measurement noise (optional; defaults to no jitter if absent)
    params['measurement_noise'] = config.get('measurement_noise', {})

    params.update(config['geometry'])
    
    return params


def sample_n_diamonds_factor(n_cfg) -> float:
    """Resolve ``system.n_diamonds_factor`` for one cut.

    * scalar ``n`` → fixed window of ``n`` diamonds (legacy behaviour).
    * ``[lo, hi]`` → log-uniform draw in ``[lo, hi]`` (inclusive).
    """
    if isinstance(n_cfg, (list, tuple)):
        if len(n_cfg) != 2:
            raise ValueError(
                f"n_diamonds_factor range must be [lo, hi], got {n_cfg!r}"
            )
        lo, hi = float(n_cfg[0]), float(n_cfg[1])
        if lo <= 0 or hi <= 0:
            raise ValueError(f"n_diamonds_factor bounds must be > 0, got [{lo}, {hi}]")
        if hi < lo:
            raise ValueError(f"n_diamonds_factor range requires lo <= hi, got [{lo}, {hi}]")
        if lo == hi:
            return lo
        return float(np.exp(np.random.uniform(np.log(lo), np.log(hi))))
    return float(n_cfg)


def sample_resolution(res_cfg) -> int:
    """Resolve ``system.resolution`` for one datapoint (shared by all cuts).

    * scalar ``n`` → fixed ``n x n`` raster (legacy behaviour).
    * ``[lo, hi]`` → integer drawn log-uniform in ``[lo, hi]`` (inclusive).

    Sampled once per datapoint so every cut shares the same grid size and
    ``np.stack`` of ``signal_raw`` stays valid.
    """
    if isinstance(res_cfg, (list, tuple)):
        if len(res_cfg) != 2:
            raise ValueError(
                f"resolution range must be [lo, hi], got {res_cfg!r}"
            )
        lo, hi = int(res_cfg[0]), int(res_cfg[1])
        if lo < 1 or hi < 1:
            raise ValueError(f"resolution bounds must be >= 1, got [{lo}, {hi}]")
        if hi < lo:
            raise ValueError(f"resolution range requires lo <= hi, got [{lo}, {hi}]")
        if lo == hi:
            return lo
        r = np.exp(np.random.uniform(np.log(lo), np.log(hi)))
        return int(np.clip(np.round(r), lo, hi))
    return int(res_cfg)


def plane_axes_from_pair(pair: tuple, Ng: int) -> np.ndarray:
    """Create plane axes from gate pair."""
    axes = np.zeros((2, Ng), dtype=float)
    axes[0, pair[0]] = 1.0
    axes[1, pair[1]] = 1.0
    return axes


def generate_cuts(Ndots: int, Nsensors: int, sensor_gate_idx: int, geometry: np.ndarray = None, base_geometry: np.ndarray = None, nearest_neighbors: bool = False) -> list:
    """
    Generate cuts (combinations of target gates).
    
    If geometry is provided, only includes cuts between dots separated by less than 1.3 * average distance.
    
    Parameters
    ----------
    Ndots : int
        Number of quantum dots
    Nsensors : int
        Number of sensors
    sensor_gate_idx : int
        Index of the sensor gate (to exclude from cuts)
    geometry : np.ndarray, optional
        Array of shape (Nd, 2) with dot positions. If provided, filters cuts by distance.
        
    Returns
    -------
    list
        List of tuples (gate_i, gate_j) representing valid cuts
    """
    # Target gates exclude the sensor gate
    target_gate_indices = [idx for idx in range(Ndots + Nsensors) if idx != sensor_gate_idx]
    plane_axis_specs = list(combinations(target_gate_indices, 2))
    
    # Filter by distance if geometry is provided
    if geometry is not None:
        if nearest_neighbors:
            if base_geometry is None:
                raise ValueError("base_geometry must be provided when nearest_neighbors=True")
            
            base_geometry = np.asarray(base_geometry)
            if base_geometry.shape[0] != (Ndots + Nsensors):
                raise ValueError(f"base_geometry must have {Ndots + Nsensors} positions, got {base_geometry.shape[0]}")
            
            # Exclude sensor_gate_idx from base_geometry
            mask = np.arange(Ndots + Nsensors) != sensor_gate_idx
            filtered_geometry = base_geometry[mask]  # (Nd-1, 2)
            filtered_indices = np.where(mask)[0]  # Indices of gates that are not sensor_gate_idx
            
            # Calculate pairwise distances between filtered positions
            geometry_expanded_i = filtered_geometry[:, np.newaxis, :]  # (Nd-1, 1, 2)
            geometry_expanded_j = filtered_geometry[np.newaxis, :, :]  # (1, Nd-1, 2)
            diff = geometry_expanded_i - geometry_expanded_j  # (Nd-1, Nd-1, 2)
            distances = np.linalg.norm(diff, axis=-1)  # (Nd-1, Nd-1)
            print(distances)
            # Find all pairs separated by exactly distance 1
            nearest_neighbor_cuts = []
            for i in range(len(filtered_indices)):
                for j in range(i + 1, len(filtered_indices)):
                    if np.isclose(distances[i, j], 1.0):
                        gate_i = filtered_indices[i]
                        gate_j = filtered_indices[j]
                        nearest_neighbor_cuts.append((gate_i, gate_j))
            print(nearest_neighbor_cuts)
            return nearest_neighbor_cuts

        else:
            geometry = np.asarray(geometry)
            if geometry.shape[0] != (Ndots + Nsensors):
                raise ValueError(f"Geometry must have {Ndots + Nsensors} positions, got {geometry.shape[0]}")
            
            # Calculate pairwise distances between all dots using vectorized operations
            # geometry[i] is position of dot i (which corresponds to gate i)
            # Expand geometry to compute all pairwise differences
            geometry_expanded_i = geometry[:, np.newaxis, :]  # (Nd, 1, 2)
            geometry_expanded_j = geometry[np.newaxis, :, :]  # (1, Nd, 2)
            diff = geometry_expanded_i - geometry_expanded_j  # (Nd, Nd, 2)
            distances = np.linalg.norm(diff, axis=-1)  # (Nd, Nd)
            
            # Calculate average distance (excluding diagonal zeros)
            mask = ~np.eye(distances.shape[0], dtype=bool)
            avg_distance = np.mean(distances[mask])
            max_distance = 1.3 * avg_distance
            
            # Filter cuts: only keep pairs where distance < 1.3 * average_distance
            filtered_cuts = []
            for gate_i, gate_j in plane_axis_specs:
                if distances[gate_i, gate_j] < max_distance:
                    filtered_cuts.append((gate_i, gate_j))

            return filtered_cuts

    return plane_axis_specs


def _select_alpha_diag_dominant(alpha_batch: np.ndarray, Ndots: int, margin: float = 1.0):
    """
    Pick a batch member whose lever-arm matrix is diagonally dominant on the
    working-dot block: for every working dot i (< Ndots) the own-gate lever
    arm alpha[i, i] exceeds `margin` times its largest cross-gate arm
    alpha[i, j] (j < Ndots, j != i). This guarantees no off-diagonal lever
    arm is larger than the corresponding diagonal one.

    Returns the first qualifying batch index, or None if none qualify.
    """
    B = alpha_batch.shape[0]
    for b in range(B):
        a = np.abs(alpha_batch[b, :Ndots, :Ndots])
        ok = True
        for i in range(Ndots):
            off = np.max(np.delete(a[i], i)) if Ndots > 1 else 0.0
            if not (a[i, i] > margin * off):
                ok = False
                break
        if ok:
            return b
    return None


def _resolve_cut_pairs(cut_pairs, Ngates: int, sensor_gate_idx: int) -> list:
    """Validate an explicit ``CSD_generation.cut_pairs`` list.

    Each entry is ``(x_gate, y_gate)``; order and orientation are kept.
    """
    cuts = []
    for pair in cut_pairs:
        if len(pair) != 2:
            raise ValueError(f"cut pair must have 2 gates, got {pair!r}")
        gx, gy = int(pair[0]), int(pair[1])
        if gx == gy:
            raise ValueError(f"cut pair repeats gate {gx}")
        for g in (gx, gy):
            if not 0 <= g < Ngates:
                raise ValueError(f"gate {g} out of range [0, {Ngates})")
            if g == sensor_gate_idx:
                raise ValueError(f"cut pair {pair!r} contains the sensor gate {sensor_gate_idx}")
        cuts.append((gx, gy))
    return cuts


def generate_datapoint(
    config: dict,
    datapoint_id: int,
    output_dir: str
) -> bool:
    """
    Generate a single data point with all cuts and save to folder.
    
    Returns:
        bool: True if successful, False otherwise
    """
    # Extract system parameters
    Ndots = config['system']['Ndots']
    Nsensors = config['system']['Nsensors']
    Ngates = config['system']['Ngates']
    Nd = Ndots + Nsensors
    sensor_idx = config['sensor_config']['sensor_idx']
    sensor_gate_idx = config['sensor_config']['sensor_gate_idx']
    n_diamonds_factor = config['system']['n_diamonds_factor']
    # Scalar → fixed; [lo, hi] → one log-uniform integer per datapoint (all cuts).
    resolution = sample_resolution(config['system']['resolution'])
    # Optional global recentering of the CSD scan window, as a fraction of the
    # per-axis diamond span. [dx, dy] shifts the whole window (positive = right/up).
    csd_center_offset = config['system'].get('csd_center_offset_frac', [0.0, 0.0])
    # Fraction along each qubit transition vector for the base voltage offset.
    # Uniform draw in [lo, hi] per qubit dot; sensor dots stay at 0.5.
    v0_fraction_range = config['system'].get('v0_fraction_range', [0.3, 0.7])
    num_realizations = config['CSD_generation']['number_of_realizations']
    base_geometry = np.array(config['geometry']['base_geometry_positions']) 
    nearest_neighbors = config['CSD_generation']['nearest_neighbors']
    csd_cfg = config.get('CSD_generation', {})
    # Canonical key is use_sensor_signal; accept legacy use_sensor as alias.
    use_sensor_signal = csd_cfg.get('use_sensor_signal', csd_cfg.get('use_sensor', True))
    if isinstance(use_sensor_signal, str):
        use_sensor_signal = use_sensor_signal.strip().lower() in ('1', 'true', 'yes')
    simulate = csd_cfg.get('simulate', True)
    save_png_images = bool(csd_cfg.get('save_png_images', False))
    # If there are no sensors, force use_sensor_signal to False
    if Nsensors == 0:
        use_sensor_signal = False
    # Convert config to params
    params = config_to_params(config)
    
    # Don't create folder yet - only create after successful generation
    num_digits = len(str(num_realizations))
    datapoint_dir = os.path.join(output_dir, f"datapoint_{datapoint_id:0{num_digits}d}")
    
    try:
        # Initialize quantum dot model
        Qdots = QuantumDotModel(Nd, Ngates, params)
        
        # Generate a pool of candidate devices so the alpha-diagonal-dominance
        # rejection below has something to choose from. A single candidate would
        # deterministically fail for the ~6% of seeds whose only device is
        # over-cross-coupled (the worker seed is fixed to the datapoint id, so a
        # retry would regenerate the identical reject).
        n_candidates = config['system'].get('n_candidate_devices', 8)
        all_distances, all_coords = Qdots._generate_dot_distances_2d_batch(
            Nconfigurations=n_candidates,
            batch_size=max(200, 4 * n_candidates),
            base_geometry = base_geometry * params['d_mean_nm'] * 1e-9
        )
        
        # Generate capacitance data
        capacitance_data = Qdots._generate_from_physics_batch(all_distances)
        
        # Select a batch member whose lever-arm matrix is diagonally dominant
        # (own-gate lever arm largest in every working-dot row). This rejects
        # over-cross-coupled devices where an off-diagonal alpha exceeds the
        # diagonal one, at no extra cost (batch already computed).
        margin = config['system'].get('alpha_diag_dominance_margin', 1.0)
        sel = _select_alpha_diag_dominant(capacitance_data['alpha'], Ndots, margin)
        if sel is None:
            print(f"Datapoint {datapoint_id:05d}: no alpha-diagonally-dominant "
                  f"batch member (margin={margin}); retrying.")
            return False

        # Extract single configuration (remove batch dimension)
        geometry = all_coords[sel]  # (Nd, 2)
        C_tilde_DD = capacitance_data['C_tilde_DD'][sel]  # (Nd, Nd)
        C_DG = capacitance_data['C_DG'][sel]  # (Nd, Ng)
        tc_meV = capacitance_data['tc_meV'][sel]  # (Nd, Nd)
        alpha = capacitance_data['alpha'][sel]  # (Nd, Ng)
        E_matrix_meV = capacitance_data['E_matrix_meV'][sel]  # (Nd, Nd)
        C_DD_inv = capacitance_data['C_DD_inv'][sel]  # (Nd, Nd)

        # --- Parameters-only mode: skip qdarts CSD simulation entirely ---
        if not simulate:
            data_dict = {
                'C_tilde_DD': C_tilde_DD[np.newaxis, :, :],  # (1, Nd, Nd)
                'C_DG': C_DG[np.newaxis, :, :],              # (1, Nd, Ng)
                'geometry': geometry[np.newaxis, :, :],      # (1, Nd, 2)
                'tc_meV': tc_meV[np.newaxis, :, :],          # (1, Nd, Nd)
                'alpha': alpha[np.newaxis, :, :],            # (1, Nd, Ng)
                'E_c': E_matrix_meV[np.newaxis, :, :],       # (1, Nd, Nd)
            }
            os.makedirs(datapoint_dir, exist_ok=True)
            np.savez(os.path.join(datapoint_dir, "data.npz"), **data_dict)
            print(f"Generated datapoint {datapoint_id:05d} (parameters only, no simulation)")
            return True

        # Deploy experiment
        qdarts_params = config['qdarts']
        system_matrices = {
            "C_tilde_DD": C_tilde_DD,
            "C_DG": C_DG,
            "tc_meV": tc_meV
        }
        
        capacitance_config = {
            "C_DD": np.abs(C_tilde_DD) * 1e18,  # Convert to attoFarads
            "C_Dg": np.abs(C_DG) * 1e18,
            "ks": None,
        }
        
        tunneling_config = {
            "tunnel_couplings": tc_meV * 1e-3,  # Convert to eV
            "temperature": qdarts_params["temperature"],
            "energy_range_factor": qdarts_params["energy_range_factor"],
        }
        
        if Nsensors > 0:
            sensor_config = {
                "sensor_dot_indices": [sensor_idx],
                "sensor_detunings": qdarts_params["sensor_detunings"],
                "noise_amplitude": qdarts_params["noise_amplitude"],
                "peak_width_multiplier": qdarts_params["peak_width_multiplier"],
            }
            experiment = Experiment(capacitance_config, tunneling_config, sensor_config)
        else:
            experiment = Experiment(capacitance_config)
        
        # Get base state and transition vectors
        cap_sim = experiment.capacitance_sim
        base_state_hint = np.zeros(cap_sim.num_dots, dtype=int)
        if Nsensors > 0:
            base_state_hint[sensor_idx] = 5
        base_state = cap_sim.find_state_of_voltage(np.zeros(cap_sim.num_dots), state_hint=base_state_hint)
        if Nsensors > 0:
            base_state[sensor_idx] = 5
        
        transition_vectors = get_virtual_gate_transitions(
            alpha=alpha,
            Nd=Nd,
            C_DD_inv=C_DD_inv,
            base_charge_state=base_state,
        )

        # Each qubit dot's first (N -> N+1) transition is placed at a random
        # fraction in [lo, hi] (system.v0_fraction_range, default [0.3, 0.7])
        # of the way from its base state to the transition, giving position
        # variety while keeping the diamond inside the frame.
        # Sensor dot(s) stay at the fixed midpoint.
        v0_lo, v0_hi = v0_fraction_range
        v0_fraction = np.full(Nd, 0.5)
        v0_fraction[:Ndots] = np.random.uniform(v0_lo, v0_hi, size=Ndots)
        v_offset_base = -np.sum(transition_vectors * v0_fraction[:, np.newaxis], axis=0)  # (Ng,)

        #v_offset_base[-1] = v_offset_base[-1]
        print("v_offset_base: ", v_offset_base)
        
        # Get coulomb diamond sizes
        coulomb_diamond_sizes = get_coulomb_diamond_sizes(C_DG)
        
        # Generate cuts. When nearest_neighbors=True we must pass geometry so the
        # Optional explicit list of (x_gate, y_gate) pairs overrides generate_cuts.
        if csd_cfg.get('cut_pairs') is not None:
            cuts = _resolve_cut_pairs(csd_cfg['cut_pairs'], Ngates, sensor_gate_idx)
        else:
            geometry_for_cuts = base_geometry if nearest_neighbors else None
            cuts = generate_cuts(Ndots,
                                 Nsensors,
                                 sensor_gate_idx,
                                 geometry=geometry_for_cuts,
                                 base_geometry=base_geometry,
                                 nearest_neighbors=nearest_neighbors)
        Ncuts = len(cuts)
        
        # Store full plane axes arrays and per-cut voltage windows
        cuts_axes = []  # Store full plane axes arrays
        # x_voltage / y_voltage: (Ncuts, 3) where 3 = [x0, x1, N]
        x_voltage_params = np.zeros((Ncuts, 3))
        y_voltage_params = np.zeros((Ncuts, 3))
        signal_cuts = []
        v_offset = v_offset_base.copy()

        # Process each cut
        for cut_idx, cut_pair in enumerate(cuts):
            axes = plane_axes_from_pair(cut_pair, Ngates)
            cuts_axes.append(axes)  # Store full axes array
            span_x = coulomb_diamond_sizes[cut_pair[0]]
            span_y = coulomb_diamond_sizes[cut_pair[1]]
            
            # Generate voltage ranges
            cut_jitter_frac = 0.1  # no jitter: keep the single diamond centered
            x_low_jitter = span_x * np.random.uniform(-cut_jitter_frac, cut_jitter_frac)
            x_high_jitter = span_x * np.random.uniform(-cut_jitter_frac, cut_jitter_frac)
            y_low_jitter = span_y * np.random.uniform(-cut_jitter_frac, cut_jitter_frac)
            y_high_jitter = span_y * np.random.uniform(-cut_jitter_frac, cut_jitter_frac)
            dx = csd_center_offset[0] * span_x
            dy = csd_center_offset[1] * span_y
            # Scalar config → fixed n; [lo, hi] → independent log-uniform draw per cut.
            n_diamonds = sample_n_diamonds_factor(n_diamonds_factor)
            x_voltages = np.linspace((0.5 - n_diamonds / 2) * span_x + x_low_jitter + dx, (0.5 + n_diamonds / 2) * span_x + x_high_jitter + dx, resolution)
            y_voltages = np.linspace((0.5 - n_diamonds / 2) * span_y + y_low_jitter + dy, (0.5 + n_diamonds / 2) * span_y + y_high_jitter + dy, resolution)

            # Store the exact window used for THIS cut (includes jitter)
            x_voltage_params[cut_idx] = [x_voltages[0], x_voltages[-1], resolution]
            y_voltage_params[cut_idx] = [y_voltages[0], y_voltages[-1], resolution]
            
            # Generate CSD / sensor float grid (stored as signal_raw; no PNG rendering)
            if use_sensor_signal:
                _xout, _yout, _, _polytopes, sensor_values, _ = experiment.generate_CSD(
                    plane_axes=axes,
                    x_voltages=x_voltages,
                    y_voltages=y_voltages,
                    v_offset=v_offset,
                    compute_polytopes=False,
                    compensate_sensors=False,
                    use_virtual_gates=False,
                    use_sensor_signal=True,
                )
                csd_signal = sensor_values[:, :, 0].T
            else:
                # Pure CSD (two-dot / just dot signal) using get_CSD_data
                v_offset_csd, minV, maxV, resolution_csd, _xout, _yout = experiment.get_plot_args(
                    x_voltages, y_voltages, axes, v_offset
                )
                
                # Use the capacitance simulator directly for pure CSD
                csimulator = experiment.capacitance_sim
                # Build the projection matrix P (N_gates x 2) from plane axes
                P = np.array(axes).T  # (N_gates, 2)
                
                # Compute CSD using get_CSD_data
                _sim_slice, CSD_data, _states = get_CSD_data(
                    csimulator,
                    P,
                    v_offset_csd,
                    minV,
                    maxV,
                    resolution_csd,
                    base_state,
                )
                csd_signal = CSD_data.T

            # Row 0 = top of the scan (flipud of QDarts pcolormesh layout).
            signal_cuts.append(np.flipud(np.asarray(csd_signal, dtype=np.float32)))
        
        cuts_axes_array = np.array(cuts_axes)
        signal_raw = np.stack(signal_cuts, axis=0)[np.newaxis, ...].astype(np.float32)
        
        # Prepare data for saving
        # Add batch dimension (batch_size=1) to match requested format
        data_dict = {
            'C_tilde_DD': C_tilde_DD[np.newaxis, :, :],  # (1, Nd, Nd)
            'C_DG': C_DG[np.newaxis, :, :],  # (1, Nd, Ng)
            'geometry': geometry[np.newaxis, :, :],  # (1, Nd, 2)
            'tc_meV': tc_meV[np.newaxis, :, :],  # (1, Nd, Nd)
            'v_offset': v_offset_base[np.newaxis, :],  # (1, Ng)
            'x_voltage': x_voltage_params[np.newaxis, :, :],  # (1, Ncuts, 3) - [x0, x1, N] for each cut
            'y_voltage': y_voltage_params[np.newaxis, :, :],  # (1, Ncuts, 3) - [y0, y1, N] for each cut
            'alpha': alpha[np.newaxis, :, :],  # (1, Nd, Ng)
            'E_c': E_matrix_meV[np.newaxis, :, :],  # (1, Nd, Nd) - using E_matrix_meV as E_c
            'cuts': cuts_axes_array[np.newaxis, :, :, :],
            SIGNAL_NPZ_KEY: signal_raw,
        }
        
        # Only create folder and save files after all computation is successful
        os.makedirs(datapoint_dir, exist_ok=True)
        np.savez(os.path.join(datapoint_dir, "data.npz"), **data_dict)
        # Optional preview PNGs from the same grids stored in signal_raw.
        if save_png_images:
            for cut_idx, cut in enumerate(signal_cuts):
                plt.imsave(
                    os.path.join(datapoint_dir, f"cut_{cut_idx}.png"),
                    cut,
                    cmap="viridis",
                )
        
        print(f"Generated datapoint {datapoint_id:05d} with {Ncuts} cuts")
        return True
        
    except Exception as e:
        print(f"Error generating datapoint {datapoint_id:05d}: {e}")
        import traceback
        traceback.print_exc()
        # Clean up folder if it was created (shouldn't happen, but just in case)
        if os.path.exists(datapoint_dir):
            try:
                import shutil
                shutil.rmtree(datapoint_dir)
            except:
                pass
        return False

def print_keys_in_datapoint(path_to_file: str) -> dict:
    """
    Print all keys in a datapoint.
    """
    keys = list(np.load(path_to_file).keys())
    return keys

def _load_one_datapoint(npz_path: str, keys: list, load_images: bool):
    """Load metadata keys from npz; optionally load model inputs from ``signal_raw``."""
    try:
        data = np.load(npz_path)
        for key in keys:
            if key not in data:
                raise KeyError(f"Key '{key}' not found in {npz_path}")
        single_dict = {key: np.array(data[key], copy=True) for key in keys}
        images = None
        if load_images:
            stacked = load_folder_cut_images(npz_path)
            images = [torch.from_numpy(stacked[i].copy()) for i in range(stacked.shape[0])]
        return (True, single_dict, images, None)
    except Exception as e:
        return (False, None, None, str(e))


def get_dataset_cache_path(dataset_path: str, cache_name: str = "cached.h5") -> str:
    """Return the path where a packed dataset cache (HDF5) for this dataset would be stored."""
    return os.path.join(dataset_path.rstrip(os.sep), cache_name)


def normalize_dataset_paths(dataset_path: str | list | tuple) -> list[str]:
    """Accept a single path or a list; return a non-empty list of trailing-slash paths."""
    if isinstance(dataset_path, str):
        paths = [dataset_path]
    elif isinstance(dataset_path, (list, tuple)):
        paths = list(dataset_path)
    else:
        raise TypeError(
            f"paths.dataset_path must be str or list[str], got {type(dataset_path)}"
        )
    if not paths:
        raise ValueError("paths.dataset_path must be non-empty")
    for p in paths:
        if not isinstance(p, str):
            raise TypeError(f"Each dataset_path entry must be str, got {type(p)}")
    return [p.rstrip(os.sep) + os.sep for p in paths]


def _load_data_from_npz_paths(
    npz_paths: list[str],
    *,
    load_images: bool = False,
    num_workers: int = 8,
) -> tuple[dict, list | torch.Tensor]:
    """Load metadata (and optionally model inputs) for an ordered list of data.npz paths."""
    if not npz_paths:
        raise ValueError("npz_paths must be non-empty")

    keys = _metadata_npz_keys(npz_paths[0])
    result_dict = {key: [] for key in keys}
    images = []
    failed = []

    def _task(item):
        idx, npz_path = item
        succ, single_dict, imgs, err = _load_one_datapoint(npz_path, keys, load_images)
        return (idx, succ, single_dict, imgs, err)

    if num_workers <= 1:
        for npz_path in tqdm(npz_paths, desc="Loading datapoints", unit="dp"):
            success, single_dict, imgs, error_msg = _load_one_datapoint(
                npz_path, keys, load_images
            )
            if success:
                for key in keys:
                    result_dict[key].append(single_dict[key])
                if load_images:
                    images.append(imgs)
            else:
                failed.append((npz_path, error_msg))
                print(f"Warning: Failed to load {npz_path}: {error_msg}")
    else:
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = list(tqdm(
                executor.map(_task, enumerate(npz_paths)),
                total=len(npz_paths),
                desc="Loading datapoints",
                unit="dp",
            ))
        results.sort(key=lambda r: r[0])
        for idx, success, single_dict, imgs, error_msg in results:
            if success:
                for key in keys:
                    result_dict[key].append(single_dict[key])
                if load_images:
                    images.append(imgs)
            else:
                failed.append((npz_paths[idx], error_msg))
                print(f"Warning: Failed to load {npz_paths[idx]}: {error_msg}")

    if failed:
        print(f"Warning: {len(failed)} file(s) failed; loaded {len(result_dict[keys[0]])}")

    if load_images and images:
        img_tensors = []
        for datapoint_imgs in images:
            img_tensors.append(torch.stack(datapoint_imgs, dim=0))
        return result_dict, torch.stack(img_tensors, dim=0)
    return result_dict, []


def build_mixed_dataset(
    dataset_paths: str | list | tuple,
    *,
    num_workers: int = 8,
    num_dps: int | None = None,
    seed: int = 42,
    load_images: bool = False,
) -> tuple[dict, list[str], list[int]]:
    """
    Build one dataset by equally sampling sources and round-robin interleaving.

    For K sources and budget ``num_dps`` (optional):
      n_per = min(len(source_i) for all i, floor(num_dps / K) if num_dps else +inf)
      sample n_per paths from each source, then interleave:
        A0, B0, C0, A1, B1, C1, ...

    Only the selected datapoints are loaded (paths are listed first).

    Returns
    -------
    data : dict
        Metadata lists aligned with ``npz_paths`` (same schema as ``load_all_data``).
    npz_paths : list[str]
        Interleaved paths for ``FolderQDSTDataset``.
    counts_per_source : list[int]
        Samples taken from each source (all equal to ``n_per`` when K>1).
    """
    paths = normalize_dataset_paths(dataset_paths)
    rng = np.random.default_rng(seed)

    source_npz = [list_datapoint_npz_paths(p) for p in paths]
    sizes = [len(p) for p in source_npz]
    k = len(paths)

    if k == 1:
        n_take = sizes[0] if num_dps is None else min(sizes[0], int(num_dps))
        if num_dps is not None and num_dps > sizes[0]:
            raise ValueError(
                f"Number of datapoints to use must be between 0 and {sizes[0]}. Got {num_dps}."
            )
        npz_paths = source_npz[0][:n_take]
        print(f"Loading {n_take} datapoints from {paths[0]}")
        data, _ = _load_data_from_npz_paths(
            npz_paths, load_images=load_images, num_workers=num_workers
        )
        return data, npz_paths, [n_take]

    n_per = min(sizes)
    if num_dps is not None:
        if num_dps < k:
            raise ValueError(
                f"num_dps={num_dps} < number of sources={k}; need at least 1 sample per source."
            )
        n_per = min(n_per, int(num_dps) // k)
    if n_per <= 0:
        raise ValueError("Mixed-dataset subsample produced n_per=0; check dataset sizes.")

    sampled = []
    for src_id, (folder, npz_list, n_i) in enumerate(zip(paths, source_npz, sizes)):
        choose = rng.choice(n_i, size=n_per, replace=False)
        sampled.append([npz_list[j] for j in choose])
        print(f"  source[{src_id}] {folder}: sampled {n_per}/{n_i}")

    # Round-robin interleave: A0, B0, ..., A1, B1, ...
    npz_paths = [sampled[s][i] for i in range(n_per) for s in range(k)]
    print(
        f"Interleaved {k} sources equally: {n_per} each → total {len(npz_paths)}"
    )

    data, _ = _load_data_from_npz_paths(
        npz_paths, load_images=load_images, num_workers=num_workers
    )
    return data, npz_paths, [n_per] * k
def _datapoint_group_sort_key(name: str):
    """Sort key for datapoint group names (datapoint_0, datapoint_1, ...)."""
    m = re.match(r"datapoint_(\d+)", name)
    return int(m.group(1)) if m else name


def cache_format_version(h5_file) -> int:
    """HDF5 cache layout: 3 = contiguous ``/signal_raw``; 4 = per-datapoint ``signal_raw``."""
    return int(h5_file.attrs.get("format_version", 3))


def cache_has_trainable_signal(h5_file) -> bool:
    """True if the cache stores ``signal_raw`` (format 3 top-level or format 4 per group)."""
    if SIGNAL_NPZ_KEY in h5_file:
        return True
    group_names = sorted(
        [k for k in h5_file.keys() if k.startswith("datapoint_")],
        key=_datapoint_group_sort_key,
    )
    return bool(group_names) and SIGNAL_NPZ_KEY in h5_file[group_names[0]]


def read_cache_signal_raw(h5_file, sample_idx: int) -> np.ndarray:
    """Load one datapoint's native ``signal_raw`` cuts ``(B, H, W)`` from a cache file."""
    if cache_format_version(h5_file) >= 4:
        return np.asarray(
            h5_file[f"datapoint_{int(sample_idx)}"][SIGNAL_NPZ_KEY][:],
            dtype=np.float32,
        )
    return np.asarray(h5_file[SIGNAL_NPZ_KEY][int(sample_idx)], dtype=np.float32)


def write_dataset_cache_h5(cache_path: str, data: dict, npz_paths: list[str]) -> None:
    """Pack metadata + ``signal_raw`` from ``npz_paths`` into one HDF5 file.

    * Uniform ``(B, H, W)`` across datapoints → format 3 (contiguous ``/signal_raw``).
    * Mixed resolutions → format 4 (``signal_raw`` under each ``datapoint_i`` group).
    """
    meta_keys = _metadata_npz_keys(npz_paths[0])
    if len(npz_paths) != len(data[meta_keys[0]]):
        raise ValueError("npz_paths length must match loaded metadata")
    signals = [
        _signal_cuts(np.load(p)[SIGNAL_NPZ_KEY]).astype(np.float32) for p in npz_paths
    ]
    shapes = {tuple(s.shape) for s in signals}
    uniform = len(shapes) == 1

    with h5py.File(cache_path, "w") as f:
        if uniform:
            f.attrs["format_version"] = 3
            sigs = np.stack(signals, axis=0)
            f.create_dataset(
                SIGNAL_NPZ_KEY,
                data=sigs,
                chunks=(1, sigs.shape[1], sigs.shape[2], sigs.shape[3]),
                compression="lzf",
            )
            for i in range(len(npz_paths)):
                grp = f.create_group(f"datapoint_{i}")
                for key in meta_keys:
                    grp.create_dataset(key, data=np.asarray(data[key][i]))
        else:
            f.attrs["format_version"] = 4
            for i, sig in enumerate(signals):
                grp = f.create_group(f"datapoint_{i}")
                for key in meta_keys:
                    grp.create_dataset(key, data=np.asarray(data[key][i]))
                grp.create_dataset(SIGNAL_NPZ_KEY, data=sig, compression="lzf")


def _load_h5_meta_chunk(args):
    """Worker: read npz metadata only (no images) from a chunk of datapoint groups."""
    cache_path, chunk_idx, group_names_chunk, data_keys = args
    data_part = {k: [] for k in data_keys}
    with h5py.File(cache_path, "r") as f:
        for name in group_names_chunk:
            grp = f[name]
            for k in data_keys:
                data_part[k].append(np.asarray(grp[k][:]))
    return (chunk_idx, data_part)


def open_dataset_cache(cache_path: str, num_workers: int = 8):
    """Open HDF5 cache metadata. Requires trainable ``signal_raw`` (fmt 3 or 4). Returns dict or None."""
    if not os.path.isfile(cache_path):
        return None
    try:
        with h5py.File(cache_path, "r") as f:
            if not cache_has_trainable_signal(f):
                return None
            group_names = sorted(
                [k for k in f.keys() if k.startswith("datapoint_")],
                key=_datapoint_group_sort_key,
            )
            if not group_names:
                return None
            data_keys = [
                k for k in f[group_names[0]].keys()
                if k != SIGNAL_NPZ_KEY and not k.startswith("cut_")
            ]

        n = len(group_names)
        data = {k: [] for k in data_keys}

        if num_workers <= 1:
            with h5py.File(cache_path, "r") as f:
                for name in tqdm(group_names, desc="Loading cache metadata", unit="dp", total=n):
                    grp = f[name]
                    for k in data_keys:
                        data[k].append(np.asarray(grp[k][:]))
        else:
            n_workers = min(num_workers, n)
            chunk_size = max(1, n // (n_workers * 4))
            chunks = [group_names[i : i + chunk_size] for i in range(0, n, chunk_size)]
            chunk_tasks = [(cache_path, idx, ch, data_keys) for idx, ch in enumerate(chunks)]
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                results = list(tqdm(
                    executor.map(_load_h5_meta_chunk, chunk_tasks),
                    total=len(chunks),
                    desc="Loading cache metadata",
                    unit="chunk",
                ))
            results.sort(key=lambda r: r[0])
            for _idx, data_part in results:
                for k in data_keys:
                    data[k].extend(data_part[k])

        return data
    except Exception:
        return None


def load_dataset_cache(
    cache_path: str,
    num_workers: int = 1,
    img_size: int | tuple[int, int] | list[int] | None = None,
):
    """Eager-load cache metadata + all model inputs into RAM. Returns (data, imgs) or None.

    Mixed native resolutions require ``img_size`` so every sample can be stacked.
    """
    del num_workers
    if not os.path.isfile(cache_path):
        return None
    try:
        with h5py.File(cache_path, "r") as f:
            if not cache_has_trainable_signal(f):
                return None
            group_names = sorted(
                [k for k in f.keys() if k.startswith("datapoint_")],
                key=_datapoint_group_sort_key,
            )
            data_keys = [
                k for k in f[group_names[0]].keys()
                if k != SIGNAL_NPZ_KEY and not k.startswith("cut_")
            ]

            data = {k: [] for k in data_keys}
            imgs_list = []
            for i, name in enumerate(
                tqdm(group_names, desc="Loading HDF5 cache", unit="dp")
            ):
                grp = f[name]
                for k in data_keys:
                    data[k].append(np.asarray(grp[k][:]))
                imgs_list.append(
                    load_cut_images(read_cache_signal_raw(f, i), img_size=img_size)
                )

        try:
            imgs = torch.from_numpy(np.stack(imgs_list, axis=0))
        except ValueError as exc:
            raise ValueError(
                "Mixed native resolutions cannot be stacked without img_size. "
                "Pass img_size (e.g. train.img_size) or use lazy loading."
            ) from exc
        return (data, imgs)
    except ValueError:
        raise
    except Exception:
        return None


def list_datapoint_npz_paths(
    path: str, folder_name: str = "datapoint", file_name: str = "data.npz"
) -> list:
    """Return sorted paths to data.npz files under datapoint_* folders."""
    paths = []
    for item in os.listdir(path):
        item_path = os.path.join(path, item)
        if os.path.isdir(item_path) and item.startswith(folder_name):
            npz_path = os.path.join(item_path, file_name)
            if os.path.exists(npz_path):
                paths.append(npz_path)
    paths.sort()
    if not paths:
        raise ValueError(f"No datapoint folders with {file_name} found in {path}")
    return paths


def load_all_data(
    path: str,
    load_images: bool = False,
    folder_name: str = "datapoint",
    file_name: str = "data.npz",
    num_workers: int = 8,
):
    """
    Load all datapoints from subfolders under the given path.
    
    Metadata excludes ``signal_raw`` (loaded on demand during training). Returns
    aligned ``datapoint_*/data.npz`` paths via ``list_datapoint_npz_paths`` for prepack.
    """
    # Find all folders matching the pattern
    datapoint_folders = []
    missing_folders = []
    failed_folders = []
    total_folders = 0
    
    for item in os.listdir(path):
        item_path = os.path.join(path, item)
        if os.path.isdir(item_path) and item.startswith(folder_name):
            total_folders += 1
            npz_path = os.path.join(item_path, file_name)
            if os.path.exists(npz_path):
                datapoint_folders.append(npz_path)
            else:
                missing_folders.append(item_path)
    
    if not datapoint_folders:
        raise ValueError(f"No datapoint folders with {file_name} found in {path}")
    
    # Report missing folders if any
    if missing_folders:
        print(f"Warning: {len(missing_folders)} datapoint folder(s) are missing {file_name}:")
        for missing_folder in sorted(missing_folders)[:10]:  # Show first 10
            try:
                folder_contents = os.listdir(missing_folder)
                if folder_contents:
                    print(f"  - {os.path.basename(missing_folder)}: contains {folder_contents}")
                else:
                    print(f"  - {os.path.basename(missing_folder)}: empty folder")
            except Exception as e:
                print(f"  - {os.path.basename(missing_folder)}: error accessing folder ({e})")
        if len(missing_folders) > 10:
            print(f"  ... and {len(missing_folders) - 10} more")
        print(f"Total folders found: {total_folders}, folders with {file_name}: {len(datapoint_folders)}, missing: {len(missing_folders)}")
    
    # Sort folders to ensure consistent ordering
    datapoint_folders.sort()
    keys = _metadata_npz_keys(datapoint_folders[0])
    
    # Initialize dictionary with empty lists for each key
    result_dict = {key: [] for key in keys}
    images = []

    def _task(item):
        idx, npz_path = item
        succ, single_dict, imgs, err = _load_one_datapoint(npz_path, keys, load_images)
        return (idx, succ, single_dict, imgs, err)

    if num_workers <= 1:
        # Sequential loading
        for npz_path in tqdm(datapoint_folders, desc="Loading datapoints", unit="dp"):
            success, single_dict, imgs, error_msg = _load_one_datapoint(npz_path, keys, load_images)
            if success:
                for key in keys:
                    result_dict[key].append(single_dict[key])
                if load_images:
                    images.append(imgs)
            else:
                failed_folders.append((npz_path, error_msg))
                print(f"Warning: Failed to load {npz_path}: {error_msg}")
    else:
        # Parallel loading
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            results = list(tqdm(
                executor.map(_task, enumerate(datapoint_folders)),
                total=len(datapoint_folders),
                desc="Loading datapoints",
                unit="dp",
            ))
        results.sort(key=lambda r: r[0])
        for idx, success, single_dict, imgs, error_msg in results:
            if success:
                for key in keys:
                    result_dict[key].append(single_dict[key])
                if load_images:
                    images.append(imgs)
            else:
                failed_folders.append((datapoint_folders[idx], error_msg))
                print(f"Warning: Failed to load {datapoint_folders[idx]}: {error_msg}")

    # Report summary
    print(f"Loading {len(datapoint_folders)} datapoints from {path}.")
    if len(datapoint_folders) > 0:
        print(f"First file: {datapoint_folders[0]}, Last file: {datapoint_folders[-1]}")
    if failed_folders:
        print(f"Warning: {len(failed_folders)} file(s) failed to load. Successfully loaded: {len(result_dict[keys[0]])} datapoints")
    
    # Convert images from list of lists to tensor if load_images is True
    if load_images and images:
        print(f"Starting to load and preprocess images...")
        # Convert imgs: list of lists of tensors -> tensor of shape (N, num_branches, 1, H, W)
        img_tensors = []
        for datapoint_imgs in images:
            # Stack the num_branches images for this datapoint: (num_branches, 1, H, W)
            stacked = torch.stack(datapoint_imgs, dim=0)
            img_tensors.append(stacked)
        images_tensor = torch.stack(img_tensors, dim=0)  # (N, num_branches, 1, H, W)
        return result_dict, images_tensor, missing_folders, failed_folders
    
   
    # Validation before returning
    if load_images and images:
        # Validate alignment
        num_data_points = len(result_dict[keys[0]])
        num_images = len(images)
        if num_data_points != num_images:
            raise ValueError(
                f"Data/Image mismatch: {num_data_points} data points but {num_images} image sets. "
                f"This indicates some datapoints failed to load images. Please check failed_folders."
            )
    return result_dict, images, missing_folders, failed_folders


def resolve_img_size_cfg(train_cfg: dict | None) -> tuple[int, int] | None:
    """
    Parse ``train.img_size`` from a training config.

    Accepted forms:
      - missing / false / null  → disabled (return None; native resolution)
      - int                     → square ``(size, size)``
      - [H, W] / (H, W)         → that spatial size
    """
    if not train_cfg:
        return None
    raw = train_cfg.get("img_size", None)
    if raw is False or raw is None:
        return None
    if isinstance(raw, bool):
        raise TypeError("train.img_size must be int, [H, W], or null; got bool")
    if isinstance(raw, int):
        if raw <= 0:
            raise ValueError(f"train.img_size must be > 0, got {raw}")
        return (int(raw), int(raw))
    if isinstance(raw, (list, tuple)) and len(raw) == 2:
        h, w = int(raw[0]), int(raw[1])
        if h <= 0 or w <= 0:
            raise ValueError(f"train.img_size [H, W] must be > 0, got {raw}")
        return (h, w)
    raise TypeError(
        f"train.img_size must be int, [H, W], or null; got {type(raw).__name__}"
    )


def apply_img_resize(
    imgs: torch.Tensor,
    img_size: int | tuple[int, int] | list[int] | None,
) -> torch.Tensor:
    """
    Bilinear-resize the spatial dims of ``imgs`` to ``img_size``.

    ``imgs`` may be ``(H, W)``, ``(C, H, W)``, ``(B, C, H, W)``, or
    ``(N, B, C, H, W)``. ``img_size`` is an int (square) or ``(H, W)``.
    ``None`` leaves the tensor unchanged.
    """
    if img_size is None or imgs is None:
        return imgs
    if isinstance(img_size, int):
        hw = (int(img_size), int(img_size))
    elif isinstance(img_size, (list, tuple)) and len(img_size) == 2:
        hw = (int(img_size[0]), int(img_size[1]))
    else:
        raise TypeError(
            f"img_size must be int, [H, W], or None; got {type(img_size).__name__}"
        )
    if tuple(int(d) for d in imgs.shape[-2:]) == hw:
        return imgs
    orig_shape = imgs.shape
    if imgs.ndim == 2:
        x = imgs.unsqueeze(0).unsqueeze(0)
        c = 1
    elif imgs.ndim >= 3:
        c = int(orig_shape[-3])
        x = imgs.reshape(-1, c, int(orig_shape[-2]), int(orig_shape[-1]))
    else:
        raise ValueError(f"imgs must have at least 2 dims, got shape {tuple(orig_shape)}")
    x = torch.nn.functional.interpolate(
        x, size=hw, mode="bilinear", align_corners=False
    )
    return x.reshape(*orig_shape[:-2], *hw)

def _stripe_starts(length: int, n: int, d: int) -> list[int]:
    """
    Start indices of n stripes of width d, spread as evenly as possible over
    `length` pixels, with equal-sized margins at both ends.

    The gap between consecutive stripes varies by at most 1 pixel, and the
    rounding leftovers are distributed across all gaps instead of piling up
    at the far edge.
    """
    if n <= 0:
        return []
    total_gap = length - n * d
    if total_gap < 0:
        raise ValueError(f"{n} stripes of width {d} do not fit in {length} pixels")
    return [round(total_gap * (i + 1) / (n + 1)) + i * d for i in range(n)]


def img_cut_mask(
    Nx: int,
    Ny: int,
    dx: int,
    dy: int,
    res=[128, 128],
    offset=(0, 0),
    type: str = "stripes",
    reduce_factor: int = 3,
    nth_points: int | None = None,
) -> tuple[torch.Tensor, float]:
    """
    Build a binary occlusion mask over an image of size ``res``.

    ``type="stripes"``: Nx horizontal stripes of width dx and Ny vertical
    stripes of width dy, uniformly distributed over the image.

    ``type="points"``: keep a lattice of pixels, one every ``reduce_factor``
    steps in each axis, starting at ``offset=(oy, ox)``. Visible fraction is
    about ``1 / reduce_factor**2``. ``nth_points`` is an alias for
    ``reduce_factor``.

    ``type="black"``: fully occluded (all zeros). Stripe/point parameters
    are ignored.

    Returns
    -------
    mask : torch.Tensor
        (res[0], res[1]) tensor with 1 on visible pixels, 0 elsewhere.
    visible_percentage : float
        Fraction of the image covered by the mask, in percent.
    """
    mask = torch.zeros(res[0], res[1])
    if nth_points is not None:
        reduce_factor = int(nth_points)

    if type == "stripes":
        for start in _stripe_starts(res[0], Nx, dx):
            mask[start:start + dx] = 1

        for start in _stripe_starts(res[1], Ny, dy):
            mask[:, start:start + dy] = 1
    elif type == "points":
        reduce_factor = int(reduce_factor)
        if reduce_factor < 1:
            raise ValueError(f"reduce_factor must be >= 1, got {reduce_factor}")
        oy, ox = int(offset[0]), int(offset[1])
        if oy < 0 or ox < 0:
            raise ValueError(f"offset must be non-negative, got {offset}")
        mask[oy::reduce_factor, ox::reduce_factor] = 1
    elif type == "black":
        mask = torch.zeros(res[0], res[1])
    else:
        raise ValueError(f"Invalid type: {type}. Valid types are: stripes, points, black")

    visible_percentage = (mask.sum() / (res[0] * res[1])).item() * 100

    return mask, visible_percentage


VALID_IMG_CUT_MASK_TYPES = ("stripes", "points", "black")

# Defaults used when train.img_cut_mask is true without an explicit params block.
DEFAULT_IMG_CUT_MASK_PARAMS = {
    "type": "stripes",
    "Nx": 5,
    "Ny": 5,
    "dx": 5,
    "dy": 5,
    "reduce_factor": 3,
    "offset": (0, 0),
}


def _merge_mask_params(*layers: dict) -> dict:
    """Merge config layers left-to-right.

    ``nth_points`` is an alias for ``reduce_factor`` unless ``reduce_factor``
    is set in the same or a later layer.
    """
    params: dict = {}
    for layer in layers:
        if not layer:
            continue
        params.update(layer)
        if "nth_points" in layer and "reduce_factor" not in layer:
            params["reduce_factor"] = layer["nth_points"]
    return params


def _parse_mask_offset(value) -> tuple[int, int]:
    if value is None:
        return (0, 0)
    if isinstance(value, (list, tuple)) and len(value) == 2:
        oy, ox = int(value[0]), int(value[1])
        if oy < 0 or ox < 0:
            raise ValueError(f"train.img_cut_mask.offset must be non-negative, got {value}")
        return (oy, ox)
    raise ValueError(
        f"train.img_cut_mask.offset must be [oy, ox], got {value!r}"
    )


def _normalize_img_cut_mask_params(params: dict) -> dict:
    mask_type = str(params.get("type", "stripes")).lower()
    if mask_type not in VALID_IMG_CUT_MASK_TYPES:
        raise ValueError(
            f"train.img_cut_mask.type must be one of {VALID_IMG_CUT_MASK_TYPES}, "
            f"got {mask_type!r}"
        )
    # Unused by type="black", but kept so build_img_cut_mask can always pass them.
    defaults = DEFAULT_IMG_CUT_MASK_PARAMS
    if mask_type == "black":
        return {
            "type": "black",
            "Nx": int(params.get("Nx", defaults["Nx"])),
            "Ny": int(params.get("Ny", defaults["Ny"])),
            "dx": int(params.get("dx", defaults["dx"])),
            "dy": int(params.get("dy", defaults["dy"])),
            "reduce_factor": int(params.get("reduce_factor", defaults["reduce_factor"])),
            "offset": _parse_mask_offset(params.get("offset", (0, 0))),
        }
    if "reduce_factor" in params:
        reduce_factor = int(params["reduce_factor"])
    elif "nth_points" in params:
        reduce_factor = int(params["nth_points"])
    else:
        reduce_factor = int(defaults["reduce_factor"])
    if reduce_factor < 1:
        raise ValueError(f"train.img_cut_mask.reduce_factor must be >= 1, got {reduce_factor}")
    return {
        "type": mask_type,
        "Nx": int(params["Nx"]),
        "Ny": int(params["Ny"]),
        "dx": int(params["dx"]),
        "dy": int(params["dy"]),
        "reduce_factor": reduce_factor,
        "offset": _parse_mask_offset(params.get("offset", (0, 0))),
    }


def resolve_img_cut_mask_cfg(train_cfg: dict | None) -> dict | None:
    """
    Parse ``train.img_cut_mask`` from a training config.

    Accepted forms:
      - missing / false / null  → disabled (return None; full image)
      - true                     → enabled with DEFAULT_IMG_CUT_MASK_PARAMS (stripes)
      - {"enabled": bool, "type": "stripes"|"points"|"black", ...}
                                 → enabled only when enabled is true

    Stripe keys: ``Nx``, ``Ny``, ``dx``, ``dy``.
    Points keys: ``reduce_factor`` (alias ``nth_points``), ``offset`` as ``[oy, ox]``.
    Black: no extra keys required (full occlusion).

    Optional companion key ``train.img_cut_mask_params`` overrides defaults
    when ``img_cut_mask`` is a bare boolean true.
    """
    if not train_cfg:
        return None
    raw = train_cfg.get("img_cut_mask", False)
    params_override = train_cfg.get("img_cut_mask_params") or {}

    if raw is False or raw is None:
        return None
    if raw is True:
        params = _merge_mask_params(DEFAULT_IMG_CUT_MASK_PARAMS, params_override)
        return _normalize_img_cut_mask_params(params)
    if isinstance(raw, dict):
        if not raw.get("enabled", True):
            return None
        params = _merge_mask_params(DEFAULT_IMG_CUT_MASK_PARAMS, params_override, raw)
        return _normalize_img_cut_mask_params(params)
    raise TypeError(
        f"train.img_cut_mask must be bool or dict, got {type(raw).__name__}"
    )


def build_img_cut_mask(mask_cfg: dict, res) -> tuple[torch.Tensor, float]:
    """Build a mask from a resolved ``img_cut_mask`` config at spatial size ``res``."""
    return img_cut_mask(
        mask_cfg["Nx"],
        mask_cfg["Ny"],
        mask_cfg["dx"],
        mask_cfg["dy"],
        res=list(res),
        offset=mask_cfg.get("offset", (0, 0)),
        type=mask_cfg.get("type", "stripes"),
        reduce_factor=mask_cfg.get("reduce_factor", 3),
    )


def format_img_cut_mask_cfg(mask_cfg: dict) -> str:
    mask_type = mask_cfg.get("type", "stripes")
    if mask_type == "black":
        return "type=black (full occlusion)"
    if mask_type == "points":
        oy, ox = mask_cfg.get("offset", (0, 0))
        return (
            f"type=points, reduce_factor={mask_cfg['reduce_factor']}, "
            f"offset=({int(oy)}, {int(ox)})"
        )
    return (
        f"type=stripes, Nx={mask_cfg['Nx']}, Ny={mask_cfg['Ny']}, "
        f"dx={mask_cfg['dx']}, dy={mask_cfg['dy']}"
    )


def apply_img_cut_mask(imgs: torch.Tensor, mask_cfg: dict) -> torch.Tensor:
    """
    Zero out pixels outside the cut mask. ``imgs`` may be (C,H,W) or (B,C,H,W);
    the mask is built from the last two dims and broadcast.
    """
    if mask_cfg is None:
        return imgs
    h, w = int(imgs.shape[-2]), int(imgs.shape[-1])
    mask, _ = build_img_cut_mask(mask_cfg, res=[h, w])
    while mask.ndim < imgs.ndim:
        mask = mask.unsqueeze(0)
    return imgs * mask.to(dtype=imgs.dtype, device=imgs.device)

def visualize_image(img: torch.Tensor) -> None:
    img_np = img.squeeze(0).cpu().numpy()   # remove channel dim

    plt.imshow(img_np, cmap="gray")
    plt.axis("off")
    plt.show()


def resolve_no_offset_cfg(model_cfg: dict | None) -> bool:
    """Read ``model.context_encoder.no_offset`` (default False)."""
    if not model_cfg:
        return False
    return bool(model_cfg.get("context_encoder", {}).get("no_offset", False))


def resolve_size_inv_cfg(model_cfg: dict | None) -> bool:
    """Read ``model.context_encoder.size_inv`` (default False)."""
    if not model_cfg:
        return False
    return bool(model_cfg.get("context_encoder", {}).get("size_inv", False))


def resolve_use_geometry_pe(model_cfg: dict | None) -> bool:
    """Whether decoder PE should use physical qubit ``(x, y)`` from ``geometry``."""
    if not model_cfg:
        return False
    return bool(model_cfg.get("use_geometry_pe", False))


def create_node_coords(
    data: dict,
    n_dots: int,
    *,
    normalize: bool = True,
) -> torch.Tensor:
    """Build decoder node coordinates from saved device geometry.

    Parameters
    ----------
    data :
        Dataset metadata with ``geometry`` entries of shape ``(Nd, 2)`` (sensors
        may follow the qubit sites).
    n_dots :
        Number of working dots; only ``geometry[:n_dots]`` is kept.
    normalize :
        If True, center each sample and scale by mean radial distance so PE
        sees relative layout rather than absolute metres.

    Returns
    -------
    torch.Tensor
        Shape ``(N_samples, n_dots, 2)``.
    """
    if "geometry" not in data:
        raise KeyError("data has no 'geometry'; cannot build node_coords")
    if n_dots is None or int(n_dots) < 1:
        raise ValueError(f"n_dots must be a positive int, got {n_dots!r}")
    n_dots = int(n_dots)

    coords = []
    for g in data["geometry"]:
        g = np.asarray(g, dtype=np.float64).squeeze()
        if g.ndim != 2 or g.shape[-1] != 2:
            raise ValueError(f"Expected geometry (Nd, 2), got shape {g.shape}")
        if g.shape[0] < n_dots:
            raise ValueError(
                f"geometry has {g.shape[0]} sites, need at least n_dots={n_dots}"
            )
        xy = g[:n_dots].astype(np.float32)
        if normalize:
            xy = xy - xy.mean(axis=0, keepdims=True)
            scale = float(np.linalg.norm(xy, axis=1).mean()) + 1e-8
            xy = xy / scale
        coords.append(xy)
    return torch.tensor(np.stack(coords), dtype=torch.float32)


def create_context(data: dict, no_offset: bool = False, size_inv: bool = False) -> torch.Tensor:
    """
    Create context vectors as torch tensors.
    
    Args:
        data: Dictionary containing 'v_offset', 'x_voltage', 'y_voltage', 'cuts'
        no_offset: If True, omit ``v_offset`` from each context vector.
            Steered from config via ``model.context_encoder.no_offset``.
        size_inv: If True, replace one-hot spanning vectors ``cuts[:, :-1]``
            with their gate indices (``argmax`` per row). Requires axis-aligned
            unit cuts. Steered from config via ``model.context_encoder.size_inv``.
    
    Returns:
        torch.Tensor of shape (N, num_branches, context_vector_size).
        With offset: concat([v_off[:-1], x_volts[:-1], y_volts[:-1], cuts_part]).
        Without offset: concat([x_volts[:-1], y_volts[:-1], cuts_part]).
        ``cuts_part`` is ``cuts[:, :-1].ravel()`` or, if ``size_inv``, the
        gate-index vector of length ``n_axes`` (typically 2).
        Use ``context.shape[-1]`` as the model ``context_vector_size``.
    """    
    context = []

    for v_off, x_volts, y_volts, cuts in zip(data['v_offset'], data['x_voltage'], data['y_voltage'], data['cuts']):
        v_off = v_off.squeeze()[:-1]
        # reshape, not squeeze: a single cut must keep its cut axis
        y_volts = np.asarray(y_volts).reshape(-1, np.shape(y_volts)[-1])
        x_volts = np.asarray(x_volts).reshape(-1, np.shape(x_volts)[-1])
        cuts = np.asarray(cuts).reshape(-1, *np.shape(cuts)[-2:])
     
        inner_list = [] # contain 3 lists: v_off, x_volts_cut_i, y_volts_cut_i
        for cut in range(cuts.shape[0]):
            cut_mat = cuts[cut][:, :-1]  # drop sensor column
            if size_inv:
                binary = np.all((cut_mat == 0) | (cut_mat == 1))
                unit_rows = np.all(np.sum(cut_mat, axis=-1) == 1)
                if not (binary and unit_rows):
                    raise ValueError(
                        "size_inv requires axis-aligned unit one-hot spanning "
                        "vectors; cannot replace them with gate indices."
                    )
                cuts_part = np.argmax(cut_mat, axis=-1).astype(np.int64)
            else:
                cuts_part = cut_mat

            if no_offset:
                inner_list.append(np.concatenate([x_volts[cut][:-1], y_volts[cut][:-1], cuts_part], axis=None))
            else:
                inner_list.append(np.concatenate([v_off, x_volts[cut][:-1], y_volts[cut][:-1], cuts_part], axis=None))
                
        context.append(inner_list)
    
    context_tensor = torch.FloatTensor(np.array(context))  # (N, num_branches, context_vector_size)
    
    return context_tensor

def dot_only_square_matrix(mat, n_dots=None):
    """Return the leading n_dots×n_dots block of a square matrix (drops sensor row/col when present)."""
    m = np.asarray(mat, dtype=np.float64).squeeze()
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"Expected a square 2D matrix, got shape {m.shape}")
    if n_dots is not None:
        if n_dots > m.shape[0]:
            raise ValueError(f"n_dots={n_dots} exceeds matrix size {m.shape[0]}")
        m = m[:n_dots, :n_dots]
    return m


def upper_triangle_flat(matrix, include_diagonal=True):
    """Flatten upper triangle of a square matrix."""
    m = np.asarray(matrix, dtype=np.float64).squeeze()
    k = 0 if include_diagonal else 1
    idx = np.triu_indices(m.shape[0], k=k)
    return m[idx]


# Non-matrix prediction targets (MLP heads on z). Packing matches create_context.
VECTOR_TASK_NAMES = frozenset({"v_offset"})


def is_vector_task(name: str, task_cfg: dict | None = None) -> bool:
    """True for MLP/vector heads (not MatrixDecoder query tasks)."""
    if task_cfg is not None and task_cfg.get("head") == "mlp":
        return True
    return name in VECTOR_TASK_NAMES


def create_outputs(data: dict, target:str="Kappa_matrix", n_dots: int = None) -> torch.Tensor:
    '''
    Function to create the outputs for the model as torch tensors.
    As the multiplication of inverse of lever arm matrix and the interaction matrix
    
    Args:
        data: Dictionary containing 'alpha' and 'E_c'
        target: Output type key
        n_dots: Number of active dots. When set, targets use only the leading
            n_dots×n_dots block (sensor row/column excluded from (n_dots+1)² matrices).
    
    Returns:
        torch.Tensor of shape (N, output_size) - flattened output matrices

    '''
    if target == "Kappa_matrix":
        alpha = data['alpha']
        e_c = data['E_c']

        outputs = []
        for alpha_i, e_c_i in zip(alpha, e_c):
            e_c_d = dot_only_square_matrix(e_c_i, n_dots)
            alpha_i = np.asarray(alpha_i, dtype=np.float64).squeeze()
            if n_dots is not None:
                alpha_i = alpha_i[:n_dots, :n_dots]
            k = np.matmul(np.linalg.inv(alpha_i), e_c_d)
            outputs.append(k.flatten())
    elif target == "tc_meV":
        outputs = [
            np.log1p(upper_triangle_flat(dot_only_square_matrix(tc_i, n_dots), include_diagonal=False))
            for tc_i in data['tc_meV']
        ]
    elif target == "E_c":
        outputs = [
            upper_triangle_flat(dot_only_square_matrix(e_i, n_dots))
            for e_i in data['E_c']
        ]
    elif target == "alpha":
        outputs = []
        for alpha_i in data['alpha']:
            a = np.asarray(alpha_i, dtype=np.float64).squeeze()
            if n_dots is not None:
                a = a[:n_dots, :n_dots]
            outputs.append(a.flatten())
    elif target == "v_offset":
        # Same packing as create_context: drop the sensor-gate entry (last).
        outputs = [
            np.asarray(v_off, dtype=np.float64).squeeze()[:-1]
            for v_off in data["v_offset"]
        ]
    else: 
        raise ValueError(
            f"Invalid target: {target}. Valid targets are: "
            "Kappa_matrix, tc_meV, E_c, alpha, v_offset"
        )
    stacked = np.stack(outputs).astype(np.float32, copy=False)
    return torch.from_numpy(stacked)


def create_outputs_multi(
    data: dict,
    tasks: list[str] | tuple[str, ...],
    n_dots: int = None,
) -> dict[str, torch.Tensor]:
    """Build flat target tensors for each task name."""
    return {task: create_outputs(data, target=task, n_dots=n_dots) for task in tasks}


def infer_n_dots_from_outputs(outputs: dict[str, torch.Tensor]) -> int:
    """Infer n_dots from matrix-task outputs; vector tasks (e.g. v_offset) are skipped."""
    if not outputs:
        raise ValueError("outputs must be non-empty")
    inferred = {}
    for name, tensor in outputs.items():
        if is_vector_task(name):
            continue
        if tensor.ndim != 2:
            raise ValueError(
                f"Expected outputs[{name!r}] to be 2D, got shape {tuple(tensor.shape)}"
            )
        inferred[name] = infer_n_dots(tensor.shape[1], name)
    if not inferred:
        raise ValueError(
            "Cannot infer n_dots: outputs contain only vector tasks "
            f"{list(outputs)}"
        )
    n_values = set(inferred.values())
    if len(n_values) != 1:
        raise ValueError(f"Inconsistent n_dots across tasks: {inferred}")
    return next(iter(n_values))


def infer_n_dots(output_dim: int, output_type: str = "tc_meV") -> int:
    """Infer matrix side length N from a flattened target vector."""
    if is_vector_task(output_type):
        raise ValueError(
            f"{output_type} is a vector task; n_dots cannot be inferred from output_dim={output_dim}"
        )
    if output_type == "tc_meV":
        n = int((1 + np.sqrt(1 + 8 * output_dim)) / 2)
        if n * (n - 1) // 2 != output_dim:
            raise ValueError(
                f"output_dim={output_dim} is not a valid off-diagonal upper-triangle size for {output_type}"
            )
        return n
    if output_type == "E_c":
        n = int((np.sqrt(8 * output_dim + 1) - 1) / 2)
        if n * (n + 1) // 2 != output_dim:
            raise ValueError(
                f"output_dim={output_dim} is not a valid upper-triangle size for {output_type}"
            )
        return n
    n = int(np.sqrt(output_dim))
    if n * n != output_dim:
        raise ValueError(f"output_dim={output_dim} is not a perfect square for {output_type}")
    return n


def matrix_to_flat(matrix: torch.Tensor, output_type: str = "tc_meV") -> torch.Tensor:
    """Convert QDST (M, N, N) matrix output to the flat format used by create_outputs."""
    if matrix.dim() != 3:
        raise ValueError(f"Expected (M, N, N) matrix, got shape {tuple(matrix.shape)}")
    if output_type == "tc_meV":
        n = matrix.shape[-1]
        idx = torch.triu_indices(n, n, offset=1, device=matrix.device)
        return matrix[:, idx[0], idx[1]]
    if output_type == "E_c":
        n = matrix.shape[-1]
        idx = torch.triu_indices(n, n, offset=0, device=matrix.device)
        return matrix[:, idx[0], idx[1]]
    return matrix.reshape(matrix.shape[0], -1)


def flat_to_matrix(vec: np.ndarray, task: str, n_dots: int) -> np.ndarray:
    """Inverse of matrix_to_flat for a single sample (numpy, no transform undone).

    ``tc_meV`` is returned as stored (log1p-transformed); callers that need the
    physical tunnel coupling apply ``np.expm1`` themselves, as training-time
    rescaling expects. For the variant that also undoes log1p internally, see
    ``src.utilities.csd_reconstruction._flat_to_matrix`` (a separate contract,
    used only inside CSD re-simulation).
    """
    if task == "alpha":
        return vec.reshape(n_dots, n_dots)
    offset = 1 if task == "tc_meV" else 0  # tc: strict upper triangle, E_c: upper incl. diag
    mat = np.zeros((n_dots, n_dots))
    iu = np.triu_indices(n_dots, k=offset)
    mat[iu] = vec
    mat.T[iu] = vec
    return mat


def ensure_dir_exists(directory: str) -> None:
    """
    Ensure that a directory exists, creating it if necessary.
    
    Parameters
    ----------
    directory : str
        Path to the directory to ensure exists
    """
    if directory:  # Only create if directory path is not empty
        os.makedirs(directory, exist_ok=True)

def ensure_2d_array(x: np.ndarray) -> np.ndarray:
    """
    Ensure the array is 2D.
    """
    if x.ndim == 1:
        x = x[:, None]
    return x
 
def robust_scaling_fit(x: np.ndarray, eps: float = 1e-8) -> dict:
    """
    x: array-like, shape (n_samples,) or (n_samples, n_targets)
    """
    x= np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]

    median = np.median(x, axis=0)
    q75 = np.percentile(x, 75, axis=0)
    q25 = np.percentile(x, 25, axis=0)
    iqr = np.maximum(q75 - q25, eps)

    return {
        "median": median,
        "iqr": iqr
    }

def robust_scaling(x: np.ndarray, stats: dict, verbose: bool = True) -> tuple[np.ndarray, np.float64, np.float64]:
    """
    Apply robust scaling transformation.
    
    Parameters
    ----------
    x : np.ndarray
        Training data of shape (N, features) or any shape
    stats : dict
        Statistics of the data: {"median": np.ndarray, "iqr": np.ndarray}
    verbose : bool, optional
        Whether to print the statistics (default: True)

    Returns
    -------
        - transformed_data: Robust scaled data
        - stats: Statistics of the data
        
    """
    x = ensure_2d_array(x)
    transformed_data = (x - stats['median']) / stats['iqr']
    
    stats = {'median': stats['median'], 
             'iqr': stats['iqr'],
             'mean': np.mean(transformed_data, axis=0), 
             'std': np.std(transformed_data, axis=0), 
             'max_abs': np.max(np.abs(transformed_data), axis=0),
    }

    if verbose:
        print("Robust Scaling Statistics: ")
        print(f"Mean: {stats['mean']}")
        print(f"Std: {stats['std']}")
        print(f"Max abs: {stats['max_abs']}")
        print(f"Median: {stats['median']}")
        print(f"IQR: {stats['iqr']}\n")

    return transformed_data, stats

def robust_scaling_reverse(x: np.ndarray, stats: dict) -> np.ndarray:
    """
    Reverse the robust scaling transformation.
    
    Parameters
    ----------
    x : np.ndarray
        Robust scaled data (output from robust_scaling)
    stats : dict
        Statistics of the data: {"median": np.ndarray, "iqr": np.ndarray}
    
    Returns
    -------
    np.ndarray
        Robust scaled data

    """
    x = ensure_2d_array(x)
    return x * stats['iqr'] + stats['median']