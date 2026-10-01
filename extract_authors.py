#!/usr/bin/env python
"""
extract_authors.py

Scans raw TwiBot-22 tweet files and collects the set of unique author IDs.
Output feeds preprocess_users_for_authors.py, which only embeds users
who appear in this list (i.e. users who actually authored a tweet).

Output:
    <out_dir>/authors.txt   one numeric author ID per line, no "u" prefix
"""

import os
import argparse
import ijson


def extract_authors(raw_dir: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "authors.txt")

    authors = set()
    tweet_files = sorted(
        f for f in os.listdir(raw_dir)
        if f.lower().startswith("tweet") and f.endswith(".json")
    )

    for fname in tweet_files:
        with open(os.path.join(raw_dir, fname), "r", encoding="utf-8") as f:
            for tweet in ijson.items(f, "item"):
                authors.add(str(tweet["author_id"]))

    with open(out_path, "w", encoding="utf-8") as f:
        for author_id in sorted(authors):
            f.write(author_id + "\n")

    print(f"Extracted {len(authors)} unique author IDs -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract unique tweet author IDs from raw TwiBot-22 data.")
    parser.add_argument("-r", "--raw_dir", required=True, help="Folder containing raw tweet_*.json files")
    parser.add_argument("-o", "--out_dir", required=True, help="Output folder (e.g. Data/TwiBot-22/processed)")
    args = parser.parse_args()

    extract_authors(raw_dir=args.raw_dir, out_dir=args.out_dir)
