#!/usr/bin/env python3
"""Fetch the first N MiB of a FLEURS dev audio tarball and extract the first WAV files.
Real benchmark audio without the full ~180 MB download. Uses curl (handles HF CDN redirects).
Usage: fetch_fleurs_head.py <lang> <out_dir> [mb]   # lang: ru_ru / en_us / uk_ua / ...
"""
import gzip
import os
import subprocess
import sys
import tarfile


def main():
    lang, out = sys.argv[1], sys.argv[2]
    mb = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    os.makedirs(out, exist_ok=True)
    url = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{lang}/audio/dev.tar.gz"
    part = os.path.join(out, f"head_{lang}.tar.gz.part")
    n = subprocess.run(["curl", "-sL", "-r", f"0-{mb * (1 << 20) - 1}", "-o", part, url]).returncode
    if n != 0:
        sys.exit(f"curl failed with {n}")
    got = 0
    with open(part, "rb") as raw, gzip.GzipFile(fileobj=raw) as gz, tarfile.open(fileobj=gz, mode="r|") as tf:
        for e in tf:
            if not e.isfile() or not e.name.endswith(".wav"):
                continue
            with tf.extractfile(e) as f, open(os.path.join(out, os.path.basename(e.name)), "wb") as o:
                o.write(f.read())
            got += 1
            if got >= 8:
                break
    print(f"extracted {got} wavs to {out}")
    tsv = f"https://huggingface.co/datasets/google/fleurs/resolve/main/data/{lang}/dev.tsv"
    subprocess.run(["curl", "-sL", "-o", os.path.join(out, f"{lang[:2]}_dev.tsv"), tsv])


if __name__ == "__main__":
    main()
