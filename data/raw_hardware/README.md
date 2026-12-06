# Real Hardware Tactile Dataset Placement (`UniTac-NV Dataset`)

To keep this repository lightweight and GitHub-compliant, raw hardware CSV recordings (~2 GB total) are excluded via `.gitignore`.

## Official Dataset Source
- **Repository**: [https://github.com/JiannnH/UniTac-NV](https://github.com/JiannnH/UniTac-NV)
- **Sensors**: Contactile PapillArray ($3 \times 3 \times 3$ calibrated 3-axis force/displacement pillars) & XELA uSkin ($4 \times 6 \times 3$ 16-bit Hall array), synchronized with a 6-axis FT ground-truth sensor at ~100 Hz.

## Directory Layout Required to Reproduce Run 07b
Download and extract the `UniTac-NV Dataset` into this directory so that the 7 object folders sit at:

```text
data/raw_hardware/UniTac-NV Dataset/
├── arbitrary_obj/
│   ├── papillarray/   (papil_arbitrary_1.csv .. papil_arbitrary_8.csv)
│   └── xela/          (xela_arbitrary_1.csv  .. xela_arbitrary_8.csv)
├── circular_PLA/
│   ├── papillarray/
│   └── xela/
├── circular_TPU/
├── hexagonal_PLA/
├── hexagonal_TPU/
├── square_PLA/
└── square_TPU/
```

## Reproducing Run 07b
Once placed, run:
```bash
python runs/run07b_real_hardware_unitac/run_all.py
```
Outputs (`receipt.json`, `audit_coverage_by_folder.csv`, `audit_saturation_raw_vs_artificial.csv`, `audit_early_warning_ct_vs_ekf.csv`, and `verification_log.jsonl`) will be regenerated under `runs/run07b_real_hardware_unitac/`.
