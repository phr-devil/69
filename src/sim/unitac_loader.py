"""Zero-leakage real-hardware loader & calibration fitter for the UniTac-NV Dataset.

Dataset root: D:\\Antigravity\\69\\data\\raw_hardware\\UniTac-NV Dataset
Strict zero-leakage split:
  - Calibration:  circular_PLA, square_PLA
  - Test Set A (same material, unseen geometry): hexagonal_PLA, arbitrary_obj
  - Test Set B (cross-material soft TPU mismatch): circular_TPU, square_TPU, hexagonal_TPU

Primary audit sensor: Contactile PapillArray 3x3 (N=9 taxels, calibrated 3-axis force)
paired with synchronized 6-axis FT ground truth [Fx, Fy, Fz, Tx, Ty, Tz] where
compression normal force is F_n_true = -Fz_FT.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from src.models.coupled_array import CoupledArrayParams


CALIB_FOLDERS = ("circular_PLA", "square_PLA")
TEST_A_FOLDERS = ("hexagonal_PLA", "arbitrary_obj")
TEST_B_FOLDERS = ("circular_TPU", "square_TPU", "hexagonal_TPU")


@dataclass
class RealHardwareEpisode:
    episode_id: str
    folder: str
    split: str           # "calibration" | "test_A_PLA_unseen_geom" | "test_B_TPU_mismatch"
    source_file: str
    dt_ms: float
    papil_xyz: np.ndarray  # (T, 9, 3) raw PapillArray 3x3 taxel forces [fx, fy, fz]
    ft_xyz: np.ndarray     # (T, 3) synchronized FT ground truth [Fx, Fy, F_n = -Fz]


def scan_unitac_dataset_schema(dataset_root: Path) -> Dict[str, object]:
    """Scan all 7 UniTac-NV folders and return verifiable metadata schema summary."""
    folders_info: Dict[str, object] = {}
    total_files = 0
    for d in sorted(p for p in dataset_root.iterdir() if p.is_dir()):
        f_rec: Dict[str, object] = {}
        for sensor in ("papillarray", "xela"):
            sdir = d / sensor
            if not sdir.exists():
                continue
            csvs = sorted(sdir.glob("*.csv"))
            total_files += len(csvs)
            sample_cols: List[str] = []
            sample_shape: List[int] = []
            if csvs:
                with csvs[0].open("r", encoding="utf-8") as f:
                    r = csv.reader(f)
                    sample_cols = next(r)
                    row1 = next(r)
                    sample_shape = list(np.array(json.loads(row1[2])).shape)
            f_rec[sensor] = {
                "file_count": len(csvs),
                "files": [p.name for p in csvs],
                "columns": sample_cols,
                "sensor_matrix_shape": sample_shape,
            }
        folders_info[d.name] = f_rec
    return {
        "dataset_name": "UniTac-NV Dataset",
        "data_source_type": "REAL_HARDWARE_RAW_LOG",
        "root_path": str(dataset_root),
        "total_csv_files": total_files,
        "folders": folders_info,
    }


def _load_papillarray_csv_downsampled(
    csv_path: Path, stride: int = 4, max_raw_rows: int = 120000
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Load PapillArray (T, 9, 3) and FT [Fx, Fy, -Fz] (T, 3) downsampled by ``stride``."""
    papil_list: List[np.ndarray] = []
    ft_list: List[List[float]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        r = csv.reader(f)
        next(r)  # header
        for idx, row in enumerate(r):
            if idx >= max_raw_rows:
                break
            if idx % stride != 0:
                continue
            ft = json.loads(row[4])
            sm = np.array(json.loads(row[2]), dtype=np.float64).reshape(9, 3)
            papil_list.append(sm)
            ft_list.append([float(ft[0]), float(ft[1]), -float(ft[2])])
    # Nominal raw sampling is ~100 Hz (10 ms/row) -> downsampled dt = 10 * stride ms
    return np.asarray(papil_list, dtype=np.float64), np.asarray(ft_list, dtype=np.float64), 10.0 * stride


def _extract_contact_episodes(
    papil_xyz: np.ndarray,
    ft_xyz: np.ndarray,
    folder: str,
    split: str,
    source_file: str,
    dt_ms: float,
    min_len: int = 20,
    max_len: int = 45,
    max_episodes: int = 4,
    fn_thresh: float = 0.8,
) -> List[RealHardwareEpisode]:
    """Extract contiguous real physical contact episodes (with 3-frame pre-contact buffer)."""
    fn = ft_xyz[:, 2]
    in_contact = fn > fn_thresh
    T = len(fn)
    segments: List[Tuple[int, int, float]] = []

    i = 0
    while i < T:
        if in_contact[i]:
            j = i
            while j < T and in_contact[j]:
                j += 1
            if j - i >= min_len:
                start = max(0, i - 3)
                end = min(T, start + max_len)
                if end - start >= min_len:
                    peak_fn = float(np.max(fn[start:end]))
                    peak_fxy = float(np.max(np.hypot(ft_xyz[start:end, 0], ft_xyz[start:end, 1])))
                    # Score prioritizes rich contact episodes with real normal & shear loading
                    score = peak_fn + 2.0 * peak_fxy
                    segments.append((start, end, score))
            i = j
        else:
            i += 1

    # Pick evenly spaced diverse episodes across the recording (prefer high-signal contact segments)
    if len(segments) > max_episodes:
        # Sort by chronological index after filtering top 2*max_episodes by signal richness
        top_seg = sorted(segments, key=lambda s: s[2], reverse=True)[: max_episodes * 2]
        top_seg.sort(key=lambda s: s[0])
        idxs = np.linspace(0, len(top_seg) - 1, max_episodes, dtype=int)
        chosen = [top_seg[k] for k in idxs]
    else:
        chosen = segments

    episodes: List[RealHardwareEpisode] = []
    for k, (s, e, _) in enumerate(chosen):
        episodes.append(
            RealHardwareEpisode(
                episode_id=f"{folder}_{Path(source_file).stem}_ep{k:02d}",
                folder=folder,
                split=split,
                source_file=source_file,
                dt_ms=dt_ms,
                papil_xyz=papil_xyz[s:e].copy(),
                ft_xyz=ft_xyz[s:e].copy(),
            )
        )
    return episodes


def load_unitac_splits(
    dataset_root: Path, stride: int = 4
) -> Tuple[List[RealHardwareEpisode], List[RealHardwareEpisode], List[RealHardwareEpisode]]:
    """Load strictly separated Calibration, Test A (PLA unseen geom), and Test B (TPU mismatch)."""
    calib_eps: List[RealHardwareEpisode] = []
    test_a_eps: List[RealHardwareEpisode] = []
    test_b_eps: List[RealHardwareEpisode] = []

    for folder in CALIB_FOLDERS:
        for fp in sorted((dataset_root / folder / "papillarray").glob("*.csv")):
            p_xyz, ft_xyz, dt_ms = _load_papillarray_csv_downsampled(fp, stride=stride)
            calib_eps.extend(
                _extract_contact_episodes(
                    p_xyz, ft_xyz, folder, "calibration", fp.name, dt_ms, max_episodes=8
                )
            )

    for folder in TEST_A_FOLDERS:
        csvs = sorted((dataset_root / folder / "papillarray").glob("*.csv"))
        per_file_cap = 6 if len(csvs) == 1 else 2  # 6 from hexagonal_PLA + 2*8=16 from arbitrary_obj
        for fp in csvs:
            p_xyz, ft_xyz, dt_ms = _load_papillarray_csv_downsampled(fp, stride=stride)
            test_a_eps.extend(
                _extract_contact_episodes(
                    p_xyz, ft_xyz, folder, "test_A_PLA_unseen_geom", fp.name, dt_ms, max_episodes=per_file_cap
                )
            )

    for folder in TEST_B_FOLDERS:
        for fp in sorted((dataset_root / folder / "papillarray").glob("*.csv")):
            p_xyz, ft_xyz, dt_ms = _load_papillarray_csv_downsampled(fp, stride=stride)
            test_b_eps.extend(
                _extract_contact_episodes(
                    p_xyz, ft_xyz, folder, "test_B_TPU_mismatch", fp.name, dt_ms, max_episodes=6
                )
            )

    return calib_eps, test_a_eps, test_b_eps


@dataclass
class RealHardwareCalibration:
    """Calibration parameters fitted STRICTLY on circular_PLA + square_PLA."""

    # Normal observation regression: sum(papil_z) ~ g_n * F_n + cx * F_tx + cy * F_ty + cz * z + b_n
    g_n: float
    cx: float
    cy: float
    c_z: float
    b_n: float
    alpha_z: float
    beta_z: float
    # 2D tangential alignment: [F_tx, F_ty]^T ~ R_tau @ [sum(papil_x), sum(papil_y)]^T + b_tau
    R_tau: np.ndarray    # (2, 2)
    b_tau: np.ndarray    # (2,)
    # PAC finite-sample 99% quantile residual envelopes (NO test set tuning!)
    delta_fn_total: float
    delta_ftx_total: float
    delta_fty_total: float
    delta_n_per_taxel: float
    delta_tau_per_taxel: float
    # Reference full-scale per-taxel normal reading from calibration set
    fs_ref_taxel_n: float
    # Calibrated 9-taxel CoupledArrayParams
    shield_params: CoupledArrayParams
    summary_dict: Dict[str, object]


def _to_compact_frac(val: float, denom: int = 1000) -> Fraction:
    return Fraction(round(val * denom), denom)


def fit_calibration_strictly_on_pla(
    calib_eps: Sequence[RealHardwareEpisode],
) -> RealHardwareCalibration:
    """Fit nominal linear observation kernel, hysteresis coupling, tangential alignment,
    and PAC finite-sample (99% quantile) residual envelopes strictly on Calibration split."""
    alpha_z = 0.50
    beta_z = 0.25

    sum_pz_list: List[float] = []
    sum_pxy_list: List[np.ndarray] = []
    ft_n_list: List[float] = []
    ft_xy_list: List[np.ndarray] = []
    z_list: List[float] = []
    max_taxel_z = 0.0
    dfn_steps: List[float] = []
    dft_steps: List[float] = []

    for ep in calib_eps:
        T = len(ep.ft_xyz)
        z_cur = (beta_z / (1.0 - alpha_z)) * float(ep.ft_xyz[0, 2])
        for t in range(T):
            pz_sum = float(np.sum(ep.papil_xyz[t, :, 2]))
            pxy_sum = np.sum(ep.papil_xyz[t, :, :2], axis=0)
            fn_t = float(ep.ft_xyz[t, 2])
            fxy_t = ep.ft_xyz[t, :2]
            max_taxel_z = max(max_taxel_z, float(np.max(ep.papil_xyz[t, :, 2])))

            sum_pz_list.append(pz_sum)
            sum_pxy_list.append(pxy_sum)
            ft_n_list.append(fn_t)
            ft_xy_list.append(fxy_t)
            z_list.append(z_cur)

            if t + 1 < T:
                dfn_steps.append(abs(float(ep.ft_xyz[t + 1, 2]) - fn_t))
                dft_steps.append(float(np.linalg.norm(ep.ft_xyz[t + 1, :2] - fxy_t)))
            z_cur = alpha_z * z_cur + beta_z * fn_t

    y_pz = np.asarray(sum_pz_list, dtype=np.float64)
    y_pxy = np.asarray(sum_pxy_list, dtype=np.float64)
    fn_arr = np.asarray(ft_n_list, dtype=np.float64)
    fxy_arr = np.asarray(ft_xy_list, dtype=np.float64)
    z_arr = np.asarray(z_list, dtype=np.float64)

    # 1. Fit tangential 2x2 alignment: fxy_true ~ y_pxy @ R_tau.T + b_tau
    X_tau = np.hstack([y_pxy, np.ones((len(y_pxy), 1))])
    coef_tau, _, _, _ = np.linalg.lstsq(X_tau, fxy_arr, rcond=None)
    R_tau = coef_tau[:2, :].T  # (2, 2)
    b_tau = coef_tau[2, :]     # (2,)
    fxy_pred = y_pxy @ R_tau.T + b_tau
    err_tx = np.abs(fxy_arr[:, 0] - fxy_pred[:, 0])
    err_ty = np.abs(fxy_arr[:, 1] - fxy_pred[:, 1])

    # 2. Fit normal observation kernel with shear crosstalk & hysteresis:
    #    y_pz ~ g_n * fn + cx * ftx + cy * fty + c_z * z + b_n
    X_n = np.column_stack([fn_arr, fxy_arr[:, 0], fxy_arr[:, 1], z_arr, np.ones(len(fn_arr))])
    theta_n, _, _, _ = np.linalg.lstsq(X_n, y_pz, rcond=None)
    g_n, cx, cy, c_z, b_n = [float(v) for v in theta_n]
    # Invert to force units: fn_est = (y_pz - b_n - cx*ftx - cy*fty - c_z*z) / g_n
    y_pz_pred = X_n @ theta_n
    err_fn = np.abs((y_pz - y_pz_pred) / max(abs(g_n), 0.1))

    # 3. PAC finite-sample 99% quantile envelopes on Calibration split ONLY
    n_cal = len(fn_arr)
    q99_fn = float(np.quantile(err_fn, 0.99))
    q99_tx = float(np.quantile(err_tx, 0.99))
    q99_ty = float(np.quantile(err_ty, 0.99))

    # Map total residual to N=9 per-taxel envelope: sum of 9 independent taxel bounds covers total
    N = 9
    delta_n_per_taxel = max(0.04, q99_fn / N)
    delta_tau_per_taxel = max(0.03, max(q99_tx, q99_ty) / N)

    # Build N=9 CoupledArrayParams with fitted coupling/crosstalk & calibrated bounds
    # K = I_9 (scaled in calibrated force units), K_cross carries fitted shear-to-normal crosstalk
    K_mat = tuple(
        tuple(Fraction(1) if i == j else Fraction(0) for j in range(N)) for i in range(N)
    )
    cx_f = _to_compact_frac(cx / max(abs(g_n), 0.1), 1000)
    cy_f = _to_compact_frac(cy / max(abs(g_n), 0.1), 1000)
    K_cross_mat = tuple(
        tuple(
            cx_f if j == 2 * i else (cy_f if j == 2 * i + 1 else Fraction(0))
            for j in range(2 * N)
        )
        for i in range(N)
    )
    cz_f = _to_compact_frac(c_z / max(abs(g_n), 0.1), 1000)

    # Calibrated per-step process disturbance pad from 95% quantile of calibration step deltas / N
    d_n_pad = _to_compact_frac(max(0.02, float(np.quantile(dfn_steps, 0.95)) / N), 1000)
    d_tau_pad = _to_compact_frac(max(0.02, float(np.quantile(dft_steps, 0.95)) / N), 1000)

    fs_ref_taxel = max(4.5, round(max_taxel_z / max(abs(g_n), 0.1), 2))
    shield_params = CoupledArrayParams(
        N=N,
        K_coupling=K_mat,
        K_cross=K_cross_mat,
        alpha_z=Fraction(1, 2),
        beta_z=Fraction(1, 4),
        c_z=cz_f,
        k_env_min=tuple([Fraction(1)] * N),
        k_env_max=tuple([Fraction(1)] * N),
        k_env_true=tuple([Fraction(1)] * N),
        beta_tau=Fraction(1),
        delta_n=_to_compact_frac(delta_n_per_taxel, 1000),
        delta_tau=_to_compact_frac(delta_tau_per_taxel, 1000),
        d_max_n=d_n_pad,
        d_max_tau=d_tau_pad,
        d_max_z=Fraction(0),
        y_n_min=Fraction(0),
        y_n_max=Fraction(20),  # Raw unmodified hardware (well above max single-taxel reading)
        y_tau_min=Fraction(-10),
        y_tau_max=Fraction(10),
        p_n_prior_lo=Fraction(0),
        p_n_prior_hi=Fraction(20),
        p_tau_prior_lo=Fraction(-10),
        p_tau_prior_hi=Fraction(10),
        z_prior_lo=Fraction(0),
        z_prior_hi=Fraction(12),
        u_lo=(Fraction(-2), Fraction(-2), Fraction(-2)),
        u_hi=(Fraction(2), Fraction(2), Fraction(2)),
        f_max_total=Fraction(9),      # 9.0 N overload danger threshold (calibration p95=7.7N, max=11.5N)
        f_min_taxel=Fraction(0),
        mu_min=Fraction(11, 20),      # 0.55 silicone-PLA high-shear friction warning threshold
        cone_M=8,
    )

    summary = {
        "calibration_folders": list(CALIB_FOLDERS),
        "calibration_episodes": len(calib_eps),
        "calibration_frames": n_cal,
        "fitted_normal_gain_g_n": round(g_n, 4),
        "fitted_crosstalk_cx_cy": [round(cx, 4), round(cy, 4)],
        "fitted_hysteresis_c_z": round(c_z, 4),
        "fitted_normal_bias_b_n": round(b_n, 4),
        "fitted_R_tau": [[round(float(v), 4) for v in row] for row in R_tau],
        "pac_q99_total_fn_err_N": round(q99_fn, 4),
        "pac_q99_total_ftx_err_N": round(q99_tx, 4),
        "pac_q99_total_fty_err_N": round(q99_ty, 4),
        "per_taxel_delta_n_N": round(delta_n_per_taxel, 4),
        "per_taxel_delta_tau_N": round(delta_tau_per_taxel, 4),
        "fs_ref_single_taxel_N": fs_ref_taxel,
    }

    return RealHardwareCalibration(
        g_n=g_n,
        cx=cx,
        cy=cy,
        c_z=c_z,
        b_n=b_n,
        alpha_z=alpha_z,
        beta_z=beta_z,
        R_tau=R_tau,
        b_tau=b_tau,
        delta_fn_total=q99_fn,
        delta_ftx_total=q99_tx,
        delta_fty_total=q99_ty,
        delta_n_per_taxel=delta_n_per_taxel,
        delta_tau_per_taxel=delta_tau_per_taxel,
        fs_ref_taxel_n=fs_ref_taxel,
        shield_params=shield_params,
        summary_dict=summary,
    )
