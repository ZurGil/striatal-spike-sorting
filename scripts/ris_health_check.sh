#!/bin/sh
# Is the work already in flight actually ALIVE? -- the half pipeline_audit.py cannot see.
#
#   bash scripts/ris_health_check.sh
#
# pipeline_audit.py answers "what still needs running". It says nothing about whether
# what IS running is making progress, and on 2026-12-11 that blind spot cost a day:
# a sort job died after 65 s on a transient docker-registry timeout, its dependent
# postks job sat PEND forever because the dependency could never be satisfied, and
# the pipeline read that PEND job as "still running" and waited 29 h holding 234 GB
# of scratch. Nothing anywhere said a word. This script asks the four questions that
# would have caught it within one cycle.
#
# Exit status is 0 when everything in flight is healthy, 1 when anything needs a look,
# so a scheduled run can be judged without reading the prose.
set -u

CODE=/storage2/fs1/akepecs/Active/Gil_Zur
SCRATCH=/scratch1/fs1/akepecs/zur
PROBLEMS=0

note() { printf '%s\n' "$*"; }
flag() { printf '  !! %s\n' "$*"; PROBLEMS=$((PROBLEMS + 1)); }

rssh() { ssh compute1 "$1" 2>/dev/null | tr -d '\r'; }

note "=============================================================="
note "RIS health check -- $(date '+%Y-%m-%d %H:%M')"
note "=============================================================="

JOBS=$(rssh "bjobs -w 2>/dev/null | tail -n +2")
STAGED=$(rssh "ls -1 $SCRATCH 2>/dev/null" | grep -v '^$')

note ""
note "--- staged on scratch ---"
if [ -z "$STAGED" ]; then
  note "  nothing staged"
else
  for sid in $STAGED; do
    nj=$(printf '%s\n' "$JOBS" | grep -c -- "$sid")
    note "  $sid: $nj LSF job(s)"
  done
fi

# 1. A staged session with no job at all and no results: the run died.
note ""
note "--- 1. staged but dead (no job, no results) ---"
if [ -z "$STAGED" ]; then note "  n/a"; else
  any=0
  for sid in $STAGED; do
    nj=$(printf '%s\n' "$JOBS" | grep -c -- "$sid")
    [ "$nj" != "0" ] && continue
    rr=$(rssh "test -f '$CODE/kilosort4/$sid/kilosort4/spike_clusters.npy' && echo yes || echo no")
    [ "$rr" = "yes" ] && continue
    # A session still UPLOADING also has no job and no results, and calling that a
    # dead run is a false alarm -- the first version of this check did exactly that
    # to a session that was 4 minutes into a 348 GB transfer. So compare the staged
    # probe1.dat against the one on Z: short means the copy is still running.
    zdat=""
    for r in /z/Gil/Shamir_1 /z/Gil/Popper /z/Gil/Begin_1; do
      [ -f "$r/$sid.rec/$sid.kilosort/$sid.probe1.dat" ] && zdat="$r/$sid.rec/$sid.kilosort/$sid.probe1.dat"
    done
    have=$(rssh "stat -c %s '$SCRATCH/$sid/$sid.probe1.dat' 2>/dev/null"); have=${have:-0}
    want=0; [ -n "$zdat" ] && want=$(stat -c %s "$zdat" 2>/dev/null || echo 0)
    if [ "$want" -gt 0 ] && [ "$have" -lt "$want" ]; then
      pct=$(( have * 100 / want ))
      note "  $sid is still uploading -- ${pct}% of probe1.dat is on scratch (not a fault)"
      continue
    fi
    flag "$sid is staged, has no LSF job, and has no spike_clusters.npy -- the run died"
    why=$(rssh "tail -3 $CODE/logs/ks4wf_${sid}_*.err 2>/dev/null | grep . | tail -1")
    [ -n "$why" ] && note "       last stderr: $why"
    any=1
  done
  [ "$any" = 0 ] && note "  none"
fi

# 2. A PEND job whose dependency is gone can never start. This is the exact 29 h trap.
note ""
note "--- 2. PEND jobs whose dependency has exited ---"
PENDING=$(printf '%s\n' "$JOBS" | awk '$3=="PEND" {print $1, $7}')
if [ -z "$PENDING" ]; then note "  none pending"; else
  any=0
  printf '%s\n' "$PENDING" | while read -r jid jname; do
    [ -n "$jid" ] || continue
    dep=$(rssh "bjobs -l $jid 2>/dev/null | tr -d '\n ' | grep -o 'dependencycondition[^;]*'")
    case "$jname" in
      postks_*)
        sid=$(printf '%s' "$jname" | sed 's/^postks_//')
        ksalive=$(printf '%s\n' "$JOBS" | grep -c "ks4wf_$sid")
        if [ "$ksalive" = "0" ]; then
          rr=$(rssh "test -f '$CODE/kilosort4/$sid/kilosort4/spike_clusters.npy' && echo yes || echo no")
          if [ "$rr" != "yes" ]; then
            flag "job $jid ($jname) is PEND but its ks4wf job is gone and produced nothing"
            note "       it can never start. Kill it: ssh compute1 bkill $jid"
          fi
        fi ;;
    esac
  done
  note "  (checked $(printf '%s\n' "$PENDING" | grep -c .) pending job(s))"
fi

# 3. A postks run that reported "Successfully completed" can still have failed steps.
note ""
note "--- 3. post-KS runs with failed steps ---"
RECENT=$(rssh "ls -t $CODE/logs/postks_*.out 2>/dev/null | head -6")
if [ -z "$RECENT" ]; then note "  no postks logs"; else
  any=0
  for L in $RECENT; do
    base=$(basename "$L")
    nf=$(rssh "grep -o '[0-9]* STEP(S) FAILED' '$L' 2>/dev/null | head -1 | cut -d' ' -f1")
    if [ -n "$nf" ] && [ "$nf" != "0" ]; then
      flag "$base reports $nf failed step(s)"
      rssh "grep '^  \\* STEP' '$L' 2>/dev/null | sed 's/ -- re-run.*//' | sed 's/^/       /'"
      any=1
    fi
  done
  [ "$any" = 0 ] && note "  none in the 6 most recent runs"
fi

# 4. Scratch should hold at most 2 sessions and should not hold a finished one.
note ""
note "--- 4. scratch discipline ---"
n=0; [ -n "$STAGED" ] && n=$(printf '%s\n' "$STAGED" | grep -c .)
note "  $n session(s) staged (the agreed limit is 2)"
[ "$n" -gt 2 ] && flag "more than 2 sessions on scratch"
sz=$(rssh "du -sh $SCRATCH 2>/dev/null | cut -f1")
note "  scratch holds $sz"

note ""
note "=============================================================="
if [ "$PROBLEMS" = 0 ]; then
  note "nothing in flight needs attention"
else
  note "$PROBLEMS thing(s) need attention -- see the !! lines above"
fi
note "=============================================================="
[ "$PROBLEMS" = 0 ] || exit 1
