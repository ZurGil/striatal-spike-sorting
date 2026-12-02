# -*- coding: utf-8 -*-
"""Turn a per-document artifact-database dump into the dump directory sync_session.py wants.

    python scripts/assemble_verdict_dump.py <session_id> <raw_dir> --url <artifact url>

The artifact database tooling writes one JSON file per document, at
`<raw_dir>/<collection>/<doc_id>.json`. `sync_session.py` wants one file per
collection, a dict keyed by document id, exactly as every earlier dump in
outputs/review_verdicts/ is shaped. Doing that conversion by hand is how a dump
ends up subtly different from its neighbours, so it lives here instead.

The document id carries real information that the document body does NOT: in the
`verdicts` collection the id IS the unit number, and the body holds only the
verdict and a timestamp. Flattening the dump to a list would silently discard
which unit each verdict belongs to -- so the dict-keyed shape is not cosmetic.

Writes verdicts.json, merge_verdicts.json, trial_selections.json, a
manual_verdicts.csv for reading by eye, and a MANIFEST.txt with the counts and
sha256 of each file.
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLLECTIONS = ["verdicts", "merge_verdicts", "trial_selections"]


def load_collection(raw_dir, name):
    d = os.path.join(raw_dir, name)
    if not os.path.isdir(d):
        return None
    out = {}
    for fn in os.listdir(d):
        if not fn.endswith(".json"):
            continue
        with io.open(os.path.join(d, fn), encoding="utf-8") as f:
            out[fn[:-5]] = json.load(f)
    # Numeric ids sort as numbers where they can, so the file reads in unit order.
    def key(k):
        parts = k.split("_")
        try:
            return (0, [int(p) for p in parts])
        except ValueError:
            return (1, k)
    return dict(sorted(out.items(), key=lambda kv: key(kv[0])))


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_id")
    ap.add_argument("raw_dir", help="directory holding <collection>/<doc_id>.json")
    ap.add_argument("--url", default="", help="the review artifact the dump came from")
    ap.add_argument("--dest", default=None,
                    help="where to write. Defaults to outputs/review_verdicts/<session_id>/")
    ap.add_argument("--note", default="", help="a line for the manifest")
    args = ap.parse_args()

    dest = args.dest or os.path.join(ROOT, "outputs", "review_verdicts", args.session_id)
    os.makedirs(dest, exist_ok=True)

    loaded, counts, lines = {}, {}, []
    for name in COLLECTIONS:
        docs = load_collection(args.raw_dir, name)
        if docs is None:
            print("  %-17s MISSING in %s" % (name, args.raw_dir))
            continue
        path = os.path.join(dest, name + ".json")
        with io.open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(docs, f, indent=1, sort_keys=True, ensure_ascii=False)
            f.write(u"\n")
        loaded[name] = docs

        tally = {}
        for v in docs.values():
            if isinstance(v, dict) and "verdict" in v:
                tally[v["verdict"]] = tally.get(v["verdict"], 0) + 1
        counts[name] = (len(docs), tally)
        print("  %-17s %4d document(s)  %s" % (name, len(docs), tally or ""))

    # A csv of the unit verdicts, for reading by eye without a json viewer.
    if "verdicts" in loaded:
        csv_path = os.path.join(dest, "manual_verdicts.csv")
        with io.open(csv_path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["unit_id", "verdict", "decided_at_ms", "decided_at_iso"])
            for uid, doc in loaded["verdicts"].items():
                ts = doc.get("ts")
                iso = (datetime.datetime.fromtimestamp(ts / 1000.0).isoformat(
                    timespec="seconds") if ts else "")
                w.writerow([uid, doc.get("verdict", ""), ts or "", iso])

    man = os.path.join(dest, "MANIFEST.txt")
    with io.open(man, "w", encoding="utf-8", newline="\n") as f:
        f.write(u"VERDICT DUMP -- %s\n" % args.session_id)
        f.write(u"written %s from the review tool's live database\n"
                % datetime.datetime.now().isoformat(timespec="seconds"))
        if args.url:
            f.write(u"source  %s collections %s\n" % (args.url, ", ".join(COLLECTIONS)))
        f.write(u"\n")
        label = {"verdicts": "unit verdicts", "merge_verdicts": "merge verdicts",
                 "trial_selections": "trial selections"}
        for name in COLLECTIONS:
            if name in counts:
                n, tally = counts[name]
                f.write(u"%-19s %4d   %s\n" % (label[name], n, tally or ""))
        if args.note:
            f.write(u"\n%s\n" % args.note)
        f.write(u"\nsha256                                                            file\n")
        for fn in sorted(os.listdir(dest)):
            if fn == "MANIFEST.txt":
                continue
            p = os.path.join(dest, fn)
            f.write(u"%s  %s  %d bytes\n" % (sha256(p), fn, os.path.getsize(p)))

    print("\nwrote %s" % dest)
    with io.open(man, encoding="utf-8") as f:
        print("")
        print(f.read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
