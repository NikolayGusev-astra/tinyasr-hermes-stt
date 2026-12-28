#!/usr/bin/env python3
"""WER: tinyasr vs whisper base on the same FLEURS samples, against dev.tsv references.

Inputs:
  argv[1]  - JSON: {"results": [{"file": "<name>.f32", "text": "<hyp>"}, ...]}  (tinyasr run)
  argv[2]  - JSON produced by bench_whisper.py (whisper run)
Filenames are resolved to FLEURS ids via dev.tsv lookup (en_/uk_ prefixes stripped).
"""
import json
import re
import sys


def norm(s):
    s = s.lower()
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return [w for w in s.split() if w]


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev = d[0]
        d[0] = i
        for j in range(1, len(h) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev = cur
    return d[len(h)], len(r)


def load_refs(path):
    refs = {}
    for line in open(path, encoding="utf-8"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 3:
            refs[p[1]] = p[2]
    return refs


def hyp_key(fname):
    name = fname[:-4] if fname.endswith(".f32") else fname
    if name.startswith(("en_", "uk_")):
        return name.split("_", 1)[1] + ".wav"
    return name + ".wav"


def main(tinyasr_json, whisper_json):
    refs = {}
    for path in sys.argv[3:]:
        refs.update(load_refs(path))
    whisper = json.load(open(whisper_json, encoding="utf-8"))["results"]
    ta = json.load(open(tinyasr_json, encoding="utf-8"))["results"]
    out = {}
    for label, rows in [("tinyasr", ta), ("whisper_base", whisper)]:
        tot_err = tot_words = 0
        per = []
        for row in rows:
            key = hyp_key(row["file"])
            ref = refs.get(key)
            if ref is None:
                print("NO REF:", key, file=sys.stderr)
                continue
            e, n = wer(ref, row["text"])
            tot_err += e
            tot_words += n
            per.append({"file": key, "wer": round(e / n * 100, 1) if n else 0.0})
        out[label] = {"overall_wer": round(tot_err / tot_words * 100, 1), "words": tot_words, "per_file": per}
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
