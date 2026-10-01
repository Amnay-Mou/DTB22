#!/usr/bin/env python
"""
preprocess_user_labels.py

Builds the per-user bot/human label array, aligned to the row indices
in u2i.csv (produced by preprocess_users_for_authors.py).

Output:
    <proc_dir>/user_labels.npy   int64 array, shape [num_users], 1=bot, 0=human
"""

import os
import csv
import argparse
import numpy as np


def build_labels(raw_label_csv: str, proc_dir: str) -> None:
    u2i_csv = os.path.join(proc_dir, "processed_user", "u2i.csv")

    u2i = {}
    with open(u2i_csv, encoding="utf-8") as f:
        for uid, idx in csv.reader(f):
            u2i[uid] = int(idx)

    labels = np.zeros(len(u2i), dtype=np.int64)

    with open(raw_label_csv, encoding="utf-8") as f:
        for uid, lbl in csv.reader(f):
            if uid in u2i:
                labels[u2i[uid]] = 1 if lbl.lower() == "bot" else 0

    out_path = os.path.join(proc_dir, "user_labels.npy")
    np.save(out_path, labels)
    print(f"Saved {out_path}, shape={labels.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build user_labels.npy from raw label.csv and u2i.csv.")
    parser.add_argument("-l", "--raw_label_csv", required=True, help="Path to raw label.csv")
    parser.add_argument("-p", "--proc_dir", required=True, help="Processed data root, e.g. Data/TwiBot-22/processed")
    args = parser.parse_args()

    build_labels(raw_label_csv=args.raw_label_csv, proc_dir=args.proc_dir)
