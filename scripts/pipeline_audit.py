# -*- coding: utf-8 -*-
"""What is still waiting: sorts to run, review tools to build, pages to publish.

    python scripts/pipeline_audit.py
    python scripts/pipeline_audit.py --rat Popper

Gil's pipeline, in order, and every stage is a place a session can get stuck:

    upload to RIS (<= 3 sessions at a time)
      -> kilosort, with the channel map extracted from that session's own .rec
      -> build the review tool on the cluster, in the same job
      -> copy the sort AND the tool to Z
      -> clear the staged copy off the cluster
      -> publish the tool and put its link in the Session Review Register

This reads Z and reports which sessions are sitting at which stage. It never
touches anything. It deliberately reuses session_status_report's own detectors
(`review_tool_on_z`, `concat_map`, `n_units`) rather than re-implementing them,
because two detectors that disagree is worse than none: the register would call a
session ready while this called it unbuilt, and there would be no way to tell
which was lying.

Three things it knows that a plain directory walk does not:

  * A review tool has two layouts on Z -- `review/tool/build_<stamp>/` for
    anything built since late November, and the page sitting directly in
    `review/` for the older ones. Globbing for the first alone reports
    20260915_103710 and 20260916_110311 as toolless when both have working tools.
  * A part of a joined recording is NOT a sorting candidate. 20260915_084812 got a
    GPU job queued for it in November for exactly that reason; the concat map
    suppresses it.
  * Popper's Bpod task changed on 2026-11-17 (CatchError 0 -> 1), so Popper
    recordings before that date are not analysable and sorting them would be
    wasted GPU time. They are listed separately, never in the work queue.
"""
import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from session_status_report import (ARTIFACTS, RATS, ROOT, concat_map, jload,
                                   n_units, review_tool_on_z)

# Popper's task changed here; earlier Popper recordings are not analysable.
POPPER_USABLE_FROM = "20261117"

# Gil asked for the two-day sorting check to cover "shamir's and popper's". Begin's
# recordings are from last August and are not part of that queue, so they are
# audited and shown but never counted as work waiting to be done. Add "Begin" here
# if that changes -- do not quietly widen it.
SORTING_SCOPE = ("Shamir", "Popper")


def tool_state(info):
    """(state, why) for a review tool dict from review_tool_on_z."""
    if info is None:
        return "none", "no tool built"
    missing = []
    if not info["page"]:
        missing.append("page")
    if not info["merge_candidates"]:
        missing.append("merge candidates")
    if info["layout"] != "legacy" and info["raw_shards"] == 0:
        missing.append("raw trace shards")
    if missing:
        return "incomplete", "built but missing " + ", ".join(missing)
    return "ready", "%s layout%s" % (info["layout"],
                                     "" if info["layout"] == "legacy"
                                     else ", build " + str(info["build"]))


def audit(only_rat=None):
    # Same precedence as the register: the live-counts file wins because it is
    # rewritten whenever a page is read, and the hand-kept table is the fallback.
    urls = dict(ARTIFACTS)
    closed = set()
    for k, v in (jload(os.path.join(ROOT, "outputs",
                                    "artifact_live_counts.json")) or {}).items():
        if k.startswith("_") or not isinstance(v, dict):
            continue
        if v.get("url"):
            urls[k] = v["url"]
        if v.get("review_finished"):
            closed.add(k)
    rows = []
    for rat, root in RATS:
        if only_rat and rat.lower() != only_rat.lower():
            continue
        if not os.path.isdir(root):
            continue
        sup, parts = concat_map(root)
        for name in sorted(os.listdir(root)):
            if not name.endswith(".rec"):
                continue
            sid = name[:-4]
            base = os.path.join(root, name)
            ks = os.path.join(base, sid + ".kilosort")
            k4 = os.path.join(ks, "kilosort4")
            info = review_tool_on_z(ks) if os.path.isdir(ks) else None
            st, why = tool_state(info)
            rows.append({
                "rat": rat, "session": sid,
                "raw_on_z": os.path.exists(os.path.join(base, sid + ".rec")),
                "sorted": os.path.isdir(k4),
                "n_units": n_units(k4) if os.path.isdir(k4) else None,
                "tool": st, "tool_why": why,
                "tool_path": info["path"] if info else None,
                "published": urls.get(sid),
                "superseded_by": sup.get(sid),
                "parts": parts.get(sid) or None,
                "pre_task_change": (rat == "Popper" and sid[:8] < POPPER_USABLE_FROM),
                "in_sorting_scope": rat in SORTING_SCOPE,
                "review_closed": sid in closed,
            })
    return rows


def queues(rows):
    """The three worklists, in pipeline order."""
    live = [r for r in rows if not r["superseded_by"] and not r["pre_task_change"]]
    inscope = [r for r in live if r["in_sorting_scope"]]
    return {
        # Stage 1: raw on Z, never sorted. Scope-limited -- see SORTING_SCOPE.
        "needs_kilosort": [r for r in inscope if r["raw_on_z"] and not r["sorted"]],
        "out_of_scope_unsorted": [r for r in live
                                  if not r["in_sorting_scope"]
                                  and r["raw_on_z"] and not r["sorted"]],
        # Stage 2: sorted, but the tool that should have been built in the same
        # cluster job is missing or half-built. A session whose review Gil has
        # already CLOSED and whose page is published is not waiting on anything --
        # the tool did its job and the verdicts are on Z. The 20260915 concat is
        # like that: 322 verdicts, page published, no tool files left on Z. Listing
        # it as work made the queue claim three Shamir sessions needed tools when
        # only one did, and a worklist that cries wolf stops being read.
        "needs_tool": [r for r in live
                       if r["sorted"] and r["tool"] != "ready"
                       and not (r["review_closed"] and r["published"])],
        # Reported separately: done, but the tool files are not on Z, so rebuilding
        # it would need the session staged on RIS again. A backup gap, not a queue.
        "page_without_tool_on_z": [r for r in live
                                   if r["sorted"] and r["tool"] != "ready"
                                   and r["review_closed"] and r["published"]],
        # Stage 3: tool complete on Z, but no page exists for Gil to open.
        "needs_publish": [r for r in live
                          if r["sorted"] and r["tool"] == "ready" and not r["published"]],
        # Done: sorted, tool ready, page published.
        "done": [r for r in live
                 if r["sorted"] and r["tool"] == "ready" and r["published"]],
        "skipped_pre_task_change": [r for r in rows if r["pre_task_change"]],
        "superseded": [r for r in rows if r["superseded_by"]],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rat", help="limit to one rat (Popper, Shamir, Begin)")
    ap.add_argument("--json", action="store_true", help="print the rows as JSON")
    a = ap.parse_args()

    rows = audit(a.rat)
    q = queues(rows)
    if a.json:
        print(json.dumps({"rows": rows, "queues": {k: [r["session"] for r in v]
                                                   for k, v in q.items()}}, indent=1))
        return

    print("Pipeline audit  %s" % datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
    print("=" * 72)

    def block(key, title, extra=lambda r: ""):
        g = q[key]
        print("")
        print("%s : %d" % (title, len(g)))
        if not g:
            print("   nothing")
            return
        by = {}
        for r in g:
            by.setdefault(r["rat"], []).append(r)
        for rat in sorted(by):
            print("   %s" % rat)
            for r in by[rat]:
                print("      %-32s %s" % (r["session"], extra(r)))

    block("needs_kilosort",
          "WAITING FOR KILOSORT (raw on Z, never sorted; %s only)"
          % " and ".join(SORTING_SCOPE))
    block("needs_tool", "WAITING FOR A REVIEW TOOL (sorted already)",
          lambda r: "%s units, %s" % (r["n_units"], r["tool_why"]))
    block("page_without_tool_on_z",
          "REVIEW CLOSED, but the tool files are no longer on Z (backup gap, not work)",
          lambda r: "%s units" % r["n_units"])
    block("needs_publish", "WAITING TO BE PUBLISHED (tool complete on Z)",
          lambda r: "%s units, %s" % (r["n_units"], r["tool_why"]))
    block("done", "DONE (sorted, tool ready, page published)",
          lambda r: "%s units" % r["n_units"])
    print("")
    print("   %d unsorted Begin recordings are outside the queue Gil asked for;"
          % len(q["out_of_scope_unsorted"]))
    print("   say the word and they join it.")
    block("skipped_pre_task_change",
          "NOT SORTING THESE (Popper, before the 2026-11-17 task change)")
    block("superseded", "NOT SORTING THESE (a part of a joined recording)",
          lambda r: "superseded by %s" % r["superseded_by"])

    print("")
    print("=" * 72)
    print("Next cluster batch: at most 3 sessions at a time, oldest first, and")
    print("Gil verifies which ones before anything is uploaded.")
    nk = q["needs_kilosort"]
    for r in nk[:3]:
        print("   %-8s %s" % (r["rat"], r["session"]))
    if len(nk) > 3:
        print("   ... and %d more behind them" % (len(nk) - 3))


if __name__ == "__main__":
    main()
