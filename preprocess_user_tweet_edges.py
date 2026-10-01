#!/usr/bin/env python
"""
preprocess_user_tweet_edges.py

Builds the user-tweet edge list by re-scanning raw tweet_*.json and
matching each tweet's author_id against u2i.csv, and its tweet id
against t2i.csv.

Requires u2i.csv (from preprocess_users_for_authors.py) and t2i.csv
(from preprocess_tweets.py) to already exist.

Output:
    <proc_dir>/user_tweet_edges.npy   int64 array, shape [2, num_edges]
                                       row 0 = user index, row 1 = tweet index
"""

import os
import csv
import argparse

import ijson
import numpy as np


def build_edges(raw_dir: str, proc_dir: str) -> None:
    u2i_path = os.path.join(proc_dir, "processed_user", "u2i.csv")
    t2i_path = os.path.join(proc_dir, "processed_tweet", "t2i.csv")

    with open(u2i_path, encoding="utf-8") as f:
        u2i = {uid: int(idx) for uid, idx in csv.reader(f)}
    with open(t2i_path, encoding="utf-8") as f:
        t2i = {tid: int(idx) for tid, idx in csv.reader(f)}

    print(f"Loaded {len(u2i)} users, {len(t2i)} tweets")

    edges = []
    matched = 0
    total = len(t2i)

    tweet_files = sorted(
        f for f in os.listdir(raw_dir)
        if f.startswith("tweet") and f.endswith(".json")
    )

    for fname in tweet_files:
        with open(os.path.join(raw_dir, fname), "r", encoding="utf-8") as f:
            for tweet in ijson.items(f, "item"):
                tkey = tweet.get("id")          # already "t<digits>"
                aid = tweet.get("author_id")    # numeric
                ukey = f"u{aid}"

                if tkey in t2i and ukey in u2i:
                    edges.append([u2i[ukey], t2i[tkey]])
                    matched += 1

                if matched >= total:
                    break
        if matched >= total:
            break

    print(f"Matched {matched} edges out of {total} tweets")

    if not edges:
        raise RuntimeError("No edges found - check that u2i.csv and t2i.csv were built correctly.")

    edge_arr = np.array(edges, dtype=np.int64).T  # shape [2, num_edges]
    out_path = os.path.join(proc_dir, "user_tweet_edges.npy")
    np.save(out_path, edge_arr)
    print(f"Saved {out_path} with shape {edge_arr.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build user-tweet edge list from raw tweets and the id maps.")
    parser.add_argument("-r", "--raw_dir", required=True, help="Folder containing raw tweet_*.json files")
    parser.add_argument("-p", "--proc_dir", required=True, help="Processed data root, e.g. Data/TwiBot-22/processed")
    args = parser.parse_args()

    build_edges(raw_dir=args.raw_dir, proc_dir=args.proc_dir)
