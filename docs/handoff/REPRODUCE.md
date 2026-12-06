# CT-Shield Reproduction & Environment Guide (`REPRODUCE.md`)

> **Role**: `reproduction` (G13 v2 Logical Document Role). Records the exact verified runtime environment, external dataset dependencies, lightweight vs. full execution order, and verified vs. unverified boundaries.

---

## 1. Verified Runtime Environment (Frozen Baseline)
All frozen results (`Run 01` – `Run 08`) were executed and verified on:
- **OS**: Windows (PowerShell; use `python`, not `python3`)
- **Python**: `3.12.10`
- **Pinned Packages** (see [requirements.txt](../../requirements.txt)):
  - `numpy==2.5.4`
  - `scipy==1.18.1`
  - `highspy==1.16.1` (required for `warmstart_hierarchical` in Runs 06–07b)
  - `matplotlib==3.11.2` (required only for figure generation in Run 08)
- **Pure-Stdlib Verifier Modules** (`exact_cert.py`, `stiffness_id.py`, `friction_cone.py`, `coupled_array.py`): require **zero** third-party libraries.

Install dependencies:
```powershell
pip install -r requirements.txt
```

---

## 2. External Dataset Dependency (`UniTac-NV Dataset`)
- **Required ONLY for**: Re-running `Run 07b` (`runs/run07b_real_hardware_unitac/run_all.py`). **Not required** to understand the research, run the 9 permanent regression tests, run Runs 01–07, or regenerate all 5 paper figures (Run 08 reads persisted CSVs/receipts).
- **Official Source**: [https://github.com/JiannnH/UniTac-NV](https://github.com/JiannnH/UniTac-NV) (check upstream repository for dataset license terms).
- **Placement Path**: Extract the 7 object folders (`arbitrary_obj`, `circular_PLA`, `circular_TPU`, `hexagonal_PLA`, `hexagonal_TPU`, `square_PLA`, `square_TPU`) into:
  `data/raw_hardware/UniTac-NV Dataset/` (see [data/raw_hardware/README.md](../../data/raw_hardware/README.md)).

---

## 3. Tiered Execution Order

### Tier 1 — Lightweight Read-Only Verification (~2 seconds, no external data)
1. **Permanent 9-Test Theoretical Regression Suite (Theorems 1, 4, 5)**:
   ```powershell
   python -m unittest tests/test_theorem1_regression.py tests/test_theorem4_microprobe.py tests/test_theorem5_runtime.py -v
   ```
2. **Zero-Floating-Point Dependency Isolation Check (`ISOLATION_OK`)**:
   ```powershell
   python -c "import sys; import src.verifier.exact_cert, src.observers.stiffness_id, src.cbf.friction_cone, src.models.coupled_array; bad=[m for m in ('numpy','scipy','cvxpy','highspy','matplotlib') if m in sys.modules]; assert not bad, bad; print('ISOLATION_OK')"
   ```
3. **Regenerate All 5 Publication Figures & Verify Freeze Hashes (~5 seconds)**:
   ```powershell
   python runs/run08_freeze_and_figures/run_freeze_and_plot.py
   ```

### Tier 2 — Full Simulation & Benchmark Runs (Self-Contained, No External Data)
Run sequentially if full regeneration of all simulation receipts is desired (note: wall-clock latency measurements depend on host CPU):
1. `python runs/run01_minimal_probe/run_probe.py` (~3 s)
2. `python runs/run02_stiffness_and_window/run_all.py` (~5 s)
3. `python runs/run03_active_microprobe/run_all.py` (~3 s)
4. `python runs/run04_runtime_state_machine/run_all.py` (~3 s)
5. `python runs/run05_highdim_coupled_3d/run_all.py` (~40 s)
6. `python runs/run06_realtime_and_nonlinear_audit/run_all.py` (~70 s; 10 seeds $\times$ 30 steps $\times$ 5 controllers $\times$ 2 shock scales)
7. `python runs/run07_public_dataset_audit/run_all.py` (~60 s; published-spec uSkin offline benchmark)

### Tier 3 — Real-Hardware Offline Audit (Requires UniTac-NV Raw CSVs)
8. `python runs/run07b_real_hardware_unitac/run_all.py` (~90 s; reads `data/raw_hardware/UniTac-NV Dataset/`)

---

## 4. Verification Scope & Unverified Items
- **Verified**:
  - All 9 theoretical regression tests (`PASS`) and 4 pure-stdlib module isolation (`ISOLATION_OK`).
  - SHA-256 integrity of all `src/`, `runs/run01_*`–`run07b_*` `receipt.json`, and 10 figure files recorded in [runs/FREEZE_MANIFEST.json](../../runs/FREEZE_MANIFEST.json).
  - Zero-leakage calibration/test separation in Run 07 and Run 07b.
- **Explicitly Unverified / Out of Scope**:
  - No Linux/macOS cross-OS timing benchmark has been run (absolute millisecond timings in Runs 05–07b are host-dependent on Windows Python 3.12).
  - No physical closed-loop robotic arm or real-time hardware-in-the-loop (HIL) experiment has been conducted.
  - True independent cold-read audit in a fresh context-free session has not yet been executed (`COLD_READ_NOT_RUN`).
