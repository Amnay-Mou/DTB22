#!/usr/bin/env python
"""
merge_embeddings.py

Merges the chunked *_embs_part_*.npy files produced by preprocess_tweets.py
and preprocess_users_for_authors.py into the two single files GNNNewPc.py
actually reads: tweet_embs.npy and user_embs.npy.

Run this after both preprocessing scripts have finished.
"""

import os
import glob
import argparse
import numpy as np


def merge_parts(proc_subdir: str, pattern: str, out_name: str) -> None:
    parts = sorted(glob.glob(os.path.join(proc_subdir, pattern)))
    if not parts:
        print(f"No files matched {pattern} in {proc_subdir}")
        return
    arrays = [np.load(p) for p in parts]
    merged = np.vstack(arrays)
    out_path = os.path.join(proc_subdir, out_name)
    np.save(out_path, merged)
    print(f"Merged {len(parts)} part(s) -> {out_path}, shape={merged.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge chunked tweet/user embedding parts into single files.")
    parser.add_argument("-p", "--proc_dir", required=True, help="Processed data root, e.g. Data/TwiBot-22/processed")
    args = parser.parse_args()

    user_dir = os.path.join(args.proc_dir, "processed_user")
    tweet_dir = os.path.join(args.proc_dir, "processed_tweet")

    merge_parts(user_dir, "user_embs_part_*.npy", "user_embs.npy")
    merge_parts(tweet_dir, "tweet_embs_part_*.npy", "tweet_embs.npy")
