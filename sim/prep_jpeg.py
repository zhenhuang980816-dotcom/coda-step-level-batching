# Joint Admission Control and Step-Level Batching for AIGC Services in Mobile Edge Computing
# Author: Huang Zhen
# Last modified: 2026-12-05
"""Measured JPEG sizes of the 1800 generated images (512^2, q90), in sorted-path order (the order used by the rough
estimate), written to data/jpeg_bits_s2.json.
python prep_jpeg.py --root IMAGE_DIR --out ../data/jpeg_bits_s2.json"""
import argparse
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
A = ap.parse_args()
files = sorted(glob.glob(os.path.join(A.root, "*", "*", "*.jpg")))
rel = [os.path.relpath(f, A.root) for f in files]
size = [os.path.getsize(f) for f in files]
doc = {"root": A.root, "n": len(files), "mean_kib": sum(size) / len(size) / 1024, "min_kib": min(size) / 1024,
       "max_kib": max(size) / 1024, "files": rel, "bytes": size}
json.dump(doc, open(A.out, "w"))
print(f"{doc['n']} images, mean {doc['mean_kib']:.2f} KiB, range {doc['min_kib']:.1f}-{doc['max_kib']:.1f} KiB")
