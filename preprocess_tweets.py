#!/usr/bin/env python
"""
preprocess_tweets.py

Streams raw TwiBot-22 tweet_*.json files, embeds each tweet's text with
a SentenceTransformer, and writes the embeddings out in chunks (to avoid
holding everything in memory). Also builds a tweet ID -> row index map.

Output (written into --out_dir):
    tweet_embs_part_0.npy, tweet_embs_part_1.npy, ...   chunked embeddings
    t2i.csv                                              tweet_id -> row index

Run merge_embeddings.py afterward to combine the parts into one
tweet_embs.npy file, which is what GNNNewPc.py actually reads.
"""

import os
import csv
import argparse

import ijson
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def preprocess_tweets(raw_dir: str, out_dir: str, batch_size: int = 512, max_tweets: int = None) -> None:
    os.makedirs(out_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer("all-MiniLM-L6-v2", device=device)

    t2i = {}
    texts = []
    idx = 0
    part = 0

    tweet_files = sorted(
        f for f in os.listdir(raw_dir)
        if f.startswith("tweet") and f.endswith(".json")
    )

    for fname in tweet_files:
        with open(os.path.join(raw_dir, fname), "r", encoding="utf-8") as f:
            for tweet in ijson.items(f, "item"):
                if max_tweets and idx >= max_tweets:
                    break

                tid = tweet["id"]
                t2i[tid] = idx
                texts.append(tweet.get("text", ""))
                idx += 1

                if len(texts) == batch_size:
                    emb = encoder.encode(texts, convert_to_tensor=True)
                    np.save(os.path.join(out_dir, f"tweet_embs_part_{part}.npy"), emb.cpu().numpy())
                    part += 1
                    texts.clear()

            if max_tweets and idx >= max_tweets:
                break

    # flush remainder
    if texts:
        emb = encoder.encode(texts, convert_to_tensor=True)
        np.save(os.path.join(out_dir, f"tweet_embs_part_{part}.npy"), emb.cpu().numpy())
        part += 1

    with open(os.path.join(out_dir, "t2i.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for tid, i in t2i.items():
            writer.writerow([tid, i])

    print(f"Tweets done: {idx} -> {part} part file(s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed TwiBot-22 tweets and build the tweet ID -> index map.")
    parser.add_argument("-r", "--raw_dir", required=True, help="Folder containing raw tweet_*.json files")
    parser.add_argument("-o", "--out_dir", required=True, help="Output folder (e.g. Data/TwiBot-22/processed/processed_tweet)")
    parser.add_argument("-b", "--batch_size", type=int, default=512)
    parser.add_argument("--max_tweets", type=int, default=None, help="Optional cap for quick test runs")
    args = parser.parse_args()

    preprocess_tweets(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        max_tweets=args.max_tweets,
    )
