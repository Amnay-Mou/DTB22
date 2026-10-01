#!/usr/bin/env python
"""
preprocess_users_for_authors.py

Streams raw TwiBot-22 user.json and embeds only users who appear in
authors.txt (i.e. users who actually authored at least one tweet).
This keeps the user set aligned with the tweet-author graph instead of
embedding every user in the dataset.

Requires authors.txt to already exist (see extract_authors.py).

Output (written into <proc_dir>/processed_user/):
    user_embs_part_0.npy, user_embs_part_1.npy, ...   chunked embeddings
    u2i.csv                                            user_id -> row index

Run merge_embeddings.py afterward to combine the parts into one
user_embs.npy file, which is what GNNNewPc.py actually reads.
"""

import os
import csv
import argparse

import ijson
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def preprocess_users_for_authors(raw_dir: str, proc_dir: str, batch_size: int = 512) -> None:
    out_dir = os.path.join(proc_dir, "processed_user")
    os.makedirs(out_dir, exist_ok=True)

    auth_path = os.path.join(proc_dir, "authors.txt")
    with open(auth_path, "r", encoding="utf-8") as f:
        authors = {line.strip() for line in f}
    print(f"Will embed {len(authors)} authors")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = SentenceTransformer("all-MiniLM-L6-v2", device=device)

    u2i = {}
    texts = []
    idx = 0
    part = 0

    with open(os.path.join(raw_dir, "user.json"), "r", encoding="utf-8") as f:
        for user in ijson.items(f, "item"):
            full_uid = user["id"]       # e.g. "u1217628..."
            raw_uid = full_uid[1:]      # numeric part, no "u" prefix

            if raw_uid not in authors:
                continue

            u2i[full_uid] = idx
            texts.append(user.get("description", ""))
            idx += 1

            if len(texts) == batch_size:
                emb = encoder.encode(texts, convert_to_tensor=True)
                np.save(os.path.join(out_dir, f"user_embs_part_{part}.npy"), emb.cpu().numpy())
                texts.clear()
                part += 1

    if texts:
        emb = encoder.encode(texts, convert_to_tensor=True)
        np.save(os.path.join(out_dir, f"user_embs_part_{part}.npy"), emb.cpu().numpy())
        part += 1

    with open(os.path.join(out_dir, "u2i.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for uid, i in u2i.items():
            writer.writerow([uid, i])

    print(f"Embedded {idx} users -> {part} part file(s); saved u2i.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed TwiBot-22 authors only, and build the user ID -> index map.")
    parser.add_argument("-r", "--raw_dir", required=True, help="Folder containing raw user.json")
    parser.add_argument("-p", "--proc_dir", required=True, help="Processed data root, e.g. Data/TwiBot-22/processed")
    parser.add_argument("-b", "--batch_size", type=int, default=512)
    args = parser.parse_args()

    preprocess_users_for_authors(raw_dir=args.raw_dir, proc_dir=args.proc_dir, batch_size=args.batch_size)
