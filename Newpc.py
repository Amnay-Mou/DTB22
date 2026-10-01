# import os
# import sys
# import subprocess
# import pandas as pd
# from datetime import datetime
# from pathlib import Path

# # ============================================================
# # Configuration
# # ============================================================
# TRAINING_SCRIPT = "GNNNewPc.py"          # the working script
# BASE_DIR = "Data/TwiBot-22"               # relative to project root

# #calibration_methods = ["none", "platt", "isotonic", "temp"]
# # seeds = [0, 1, 2, 3, 4]

# # Hyperparameters to sweep (adjust as needed)
# # per_batch_pos_fracs = [0.20]              # fixed for now
# # pos_weight_scales = [4.4, 4.6, 4.8]
# # thresholds = [0.83, 0.85, 0.87]
# # temperatures = [1.0]                      # only used when calib="temp"

# #Sampling‑Only (sampling, no re‑weighting, no calibration) Done
# # per_batch_pos_fracs = [0.18, 0.20, 0.22]  # active sampling
# # pos_weight_scales = [1.0]  # weight = 1 → no effect
# # thresholds = [0.83, 0.85, 0.87]
# # temperatures = [1.0]
# # seeds = [0, 2]


# # # loss‑only
# # per_batch_pos_fracs = [0.0]           # no sampling
# # pos_weight_scales   = [4.4, 4.6, 4.8]
# # thresholds          = [0.83, 0.85, 0.87]
# # temperatures        = [1.0]            # no calibration (or omit T column)
# # seeds               = [0, 2]

# # # Baseline(No Imbalance)
# # per_batch_pos_fracs = [0.0]
# # pos_weight_scales = [1.0]
# # thresholds = [0.83, 0.85, 0.87]
# # temperatures = [1.0]
# # seeds = [0, 2]

# # Loss + Sampling + Calibration
# # per_batch_pos_fracs = [0.18, 0.20, 0.22]
# # pos_weight_scales = [4.4, 4.6, 4.8]
# # thresholds = [0.83, 0.85, 0.87]
# # temperatures = [3.0, 3.3]
# # seeds = [0, 2]

# # per_batch_pos_fracs = [0.3, 0.15, 0.05]
# # pos_weight_scales = [1, 4, 2]
# # thresholds = [0.8, 0.5]
# # temperatures= [2, 3, 1]
# # seeds = [0, 2, 3]

# # # Baseline(No Imbalance)
# # per_batch_pos_fracs = [0.0]
# # pos_weight_scales = [1.0]
# # thresholds = [0.83, 0.85, 0.87]
# # temperatures = [1.0]
# # seeds = [0, 2]

# # Loss + Sampling + Calibration
# # per_batch_pos_fracs = [0.18, 0.20, 0.22]
# # pos_weight_scales = [4.4, 4.6, 4.8]
# # thresholds = [0.83, 0.85, 0.87]
# # temperatures = [3.0, 3.3]
# # seeds = [0, 2]

# # # Loss + Sampling + touu
# # per_batch_pos_fracs = [0.18, 0.20, 0.22]
# # pos_weight_scales = [4.4, 4.6, 4.8]
# # thresholds = [0.83, 0.85, 0.87]
# # calibration_methods = ['platt']
# # temperatures = [1.0]  # same as before, but T = 1
# # seeds = [7, 12]

# # Loss + Sampling + Platt + τ*
# # per_batch_pos_fracs = [0.18, 0.20, 0.22]
# # pos_weight_scales  = [4.4, 4.6, 4.8]
# # thresholds         = [0.83, 0.85, 0.87]
# # calibration_methods = ["platt"]
# # temperatures= [1.0]
# # seeds = [0, 2]

# # best pik
# per_batch_pos_fracs = [0.20]
# pos_weight_scales = [4.6]
# thresholds = [0.399]
# temperatures = [1.0]
# calibration_methods = ['platt', 'temp'] #['platt', 'none', 'temp']
# seeds = [0, 2, 4]

# # per_batch_pos_fracs = [0.18, 0.20, 0.22]
# # pos_weight_scales = [4.4, 4.6, 4.8]
# # thresholds = [0.399]
# # calibration_methods = ['platt']
# # temperatures = [1.0]
# # seeds = [12, 7, 0]


# def parse_metrics(output_text):
#     """Extract final metrics from the training script's stdout."""
#     metrics = {}
#     for line in output_text.splitlines():
#         if "PR-AUC" in line:
#             try:
#                 metrics["test_pr_auc"] = float(line.split(":")[-1].strip())
#             except:
#                 pass
#         elif line.strip().lower().startswith("accuracy"):
#             parts = line.split()
#             if len(parts) >= 2:
#                 try:
#                     metrics["accuracy"] = float(parts[1])
#                 except:
#                     pass
#         elif line.strip().startswith("P "):
#             parts = line.strip().split()
#             if parts[0] == "P" and len(parts) >= 6:
#                 try:
#                     metrics["precision"] = float(parts[1])
#                     metrics["recall"] = float(parts[3])
#                     metrics["f1"] = float(parts[5])
#                 except:
#                     pass
#     return metrics

# def run_experiment(calib, seed):
#     """Run all hyperparameter combinations for one calibration and seed."""
#     # Create output directory for this (calib, seed)
#     out_dir = Path(f"Data/TwiBot-22/step5/{calib}_seed{seed}")
#     out_dir.mkdir(parents=True, exist_ok=True)

#     # Path to the training script
#     script_path = Path(__file__).parent / TRAINING_SCRIPT

#     results = []
#     start_time = datetime.now()
#     print(f"\n=== Starting {calib}, seed={seed} at {start_time} ===")

#     for frac in per_batch_pos_fracs:
#         for T in temperatures:
#             for weight in pos_weight_scales:
#                 for thr in thresholds:
#                     log_file = out_dir / f"seed{seed}_frac{frac}_w{weight}_thr{thr}.log"

#                     cmd = [
#                         sys.executable,               # use the same interpreter
#                         str(script_path),
#                         "--seed", str(seed),
#                         "--calibrate_method", calib,
#                         "--temp_value", str(T) if calib == "platt" else "1.0",
#                         "--epoch", "40",
#                         "--base_dir", BASE_DIR,
#                         "--lr", "3e-4",
#                         "--num_neighbors", "60",
#                         "--num_neighbors_pos", "3",
#                         "--hidden_dim", "512",
#                         "--patience", "100",
#                         "--cosine_T_max", "80",
#                         "--min_lr", "1e-6",
#                         "--plateau_patience", "20",
#                         "--early_stop_eps", "0.001",
#                         "--oversample_target", "10000",
#                         "--oversample_mult", "1.0",
#                         "--per_batch_pos_frac", str(frac),
#                         "--pos_weight_scale", str(weight),
#                         "--gamma", "1.2",
#                         "--max_allowed_thr", str(thr),
#                         "--test_size", "0.04"
#                     ]

#                     print(f"    Running: frac={frac}, weight={weight}, thr={thr}")
#                     result = subprocess.run(
#                         cmd,
#                         capture_output=True,
#                         text=True,
#                         cwd=Path(__file__).parent   # important: working directory = project root
#                     )

#                     # Save full output (including errors) to log file
#                     with open(log_file, "w", encoding="utf-8") as f:
#                         f.write("=== STDOUT ===\n")
#                         f.write(result.stdout)
#                         if result.stderr:
#                             f.write("\n=== STDERR ===\n")
#                             f.write(result.stderr)

#                     # If the command failed, print error immediately for debugging
#                     if result.returncode != 0:
#                         print(f"❌ Command failed with return code {result.returncode}")
#                         print("STDERR:")
#                         print(result.stderr)
#                     else:
#                         # Parse metrics from stdout
#                         metrics = parse_metrics(result.stdout)
#                         if not metrics:
#                             print("⚠ No metrics extracted for this run (check log file).")
#                         metrics.update({
#                             "seed": seed,
#                             "calibration": calib,
#                             "per_batch_pos_frac": frac,
#                             "pos_weight_scale": weight,
#                             "max_allowed_thr": thr,
#                             "temperature": T
#                         })
#                         results.append(metrics)

#     # Save per‑(calib,seed) results
#     if results:
#         df = pd.DataFrame(results)
#         csv_path = out_dir / "sweep_results.csv"
#         df.to_csv(csv_path, index=False)
#         print(f"✅ Results saved to {csv_path}")
#     else:
#         print(f"⚠ No successful runs for {calib}, seed={seed}")

#     print(f"   Duration: {datetime.now() - start_time}")
#     return out_dir / "sweep_results.csv"   # return path for later aggregation (optional)

# # ============================================================
# # Main orchestration
# # ============================================================
# if __name__ == "__main__":
#     all_results = []
#     overall_start = datetime.now()
#     print(f"=== Step 5 training started at {overall_start} ===")

#     for calib in calibration_methods:
#         for seed in seeds:
#             result_file = run_experiment(calib, seed)
#             # If you want to collect all results in one big DataFrame later,
#             # you can read the individual CSV and append to all_results.
#             # For now we'll just let each experiment save its own file.

#     print(f"\n✅ All experiments completed. Total duration: {datetime.now() - overall_start}")

#!/usr/bin/env python
"""
run_sweep.py

Runs GNNNewPc.py as a subprocess across a grid of calibration methods and
seeds, saving per-(calibration, seed) metrics to sweep_results.csv under
Data/TwiBot-22/step5/.

Historical note: earlier sweeps in this project tested
per_batch_pos_frac, pos_weight_scale, threshold, and calibration method
combinations (sampling-only, loss-only, baseline, and combined configs).
This file keeps only the best-known configuration found during that
search; adjust the values below to re-sweep a wider grid if needed.
"""

import os
import sys
import subprocess
import pandas as pd
from datetime import datetime
from pathlib import Path

# ============================================================
# Configuration
# ============================================================
TRAINING_SCRIPT = "GNNNewPc.py"
BASE_DIR = "Data/TwiBot-22"

# Best known configuration
per_batch_pos_fracs = [0.26]
pos_weight_scales = [2.6]
thresholds = [0.45]
temperatures = [1.0]
# per_batch_pos_fracs = [0.20]
# pos_weight_scales = [4.6]
# thresholds = [0.399]
# temperatures = [1.0]  # NOTE: currently has no effect - GNNNewPc.py's temp
                       # calibration always grid-searches T internally and
                       # ignores --temp_value. Kept here for when/if that
                       # gets wired up.
calibration_methods = ['platt', 'temp', 'none']  # 'none' also available 
seeds = [9, 6]


def parse_metrics(output_text):
    """Extract final metrics from the training script's stdout."""
    metrics = {}
    for line in output_text.splitlines():
        if "PR-AUC" in line:
            try:
                metrics["test_pr_auc"] = float(line.split(":")[-1].strip())
            except ValueError:
                pass
        elif line.strip().lower().startswith("accuracy"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    metrics["accuracy"] = float(parts[1])
                except ValueError:
                    pass
        elif line.strip().startswith("P "):
            parts = line.strip().split()
            if parts[0] == "P" and len(parts) >= 6:
                try:
                    metrics["precision"] = float(parts[1])
                    metrics["recall"] = float(parts[3])
                    metrics["f1"] = float(parts[5])
                except ValueError:
                    pass
    return metrics


def run_experiment(calib, seed):
    """Run all hyperparameter combinations for one calibration method and seed."""
    out_dir = Path(f"Data/TwiBot-22/step5/{calib}_seed{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    script_path = Path(__file__).parent / TRAINING_SCRIPT

    results = []
    start_time = datetime.now()
    print(f"\n=== Starting {calib}, seed={seed} at {start_time} ===")

    for frac in per_batch_pos_fracs:
        for T in temperatures:
            for weight in pos_weight_scales:
                for thr in thresholds:
                    log_file = out_dir / f"seed{seed}_frac{frac}_w{weight}_thr{thr}.log"

                    cmd = [
                        sys.executable,
                        str(script_path),
                        "--seed", str(seed),
                        "--calibrate_method", calib,
                        "--temp_value", str(T) if calib == "temp" else "1.0",
                        "--epochs", "40",
                        "--base_dir", BASE_DIR,
                        "--lr", "3e-4",
                        "--num_neighbors", "60",
                        "--hidden_dim", "512",
                        "--patience", "100",
                        "--cosine_T_max", "80",
                        "--min_lr", "1e-6",
                        "--plateau_patience", "20",
                        "--oversample_target", "10000",
                        "--oversample_mult", "1.0",
                        "--per_batch_pos_frac", str(frac),
                        "--pos_weight_scale", str(weight),
                        "--gamma", "1.2",
                        "--max_allowed_thr", str(thr),
                        "--test_size", "0.04",
                    ]

                    print(f"    Running: frac={frac}, weight={weight}, thr={thr}")
                    result = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        cwd=Path(__file__).parent,
                    )

                    with open(log_file, "w", encoding="utf-8") as f:
                        f.write("=== STDOUT ===\n")
                        f.write(result.stdout)
                        if result.stderr:
                            f.write("\n=== STDERR ===\n")
                            f.write(result.stderr)

                    if result.returncode != 0:
                        print(f"Command failed with return code {result.returncode}")
                        print("STDERR:")
                        print(result.stderr)
                    else:
                        metrics = parse_metrics(result.stdout)
                        if not metrics:
                            print("No metrics extracted for this run (check log file).")
                        metrics.update({
                            "seed": seed,
                            "calibration": calib,
                            "per_batch_pos_frac": frac,
                            "pos_weight_scale": weight,
                            "max_allowed_thr": thr,
                            "temperature": T,
                        })
                        results.append(metrics)

    if results:
        df = pd.DataFrame(results)
        csv_path = out_dir / "sweep_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"Results saved to {csv_path}")
    else:
        print(f"No successful runs for {calib}, seed={seed}")

    print(f"   Duration: {datetime.now() - start_time}")
    return out_dir / "sweep_results.csv"


if __name__ == "__main__":
    overall_start = datetime.now()
    print(f"=== Sweep started at {overall_start} ===")

    for calib in calibration_methods:
        for seed in seeds:
            run_experiment(calib, seed)

    print(f"\nAll experiments completed. Total duration: {datetime.now() - overall_start}")