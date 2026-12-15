#!/bin/sh
# Wait out a recording and its export, count Din8 against the camera, copy the
# session to Z and verify it. The delete is NOT done here -- everything up to and
# including the verification runs unattended; the irreversible step waits until
# the numbers have been read.
#
#   bash scripts/archive_session_to_z.sh <session_id> <rat> [camera_frames]
#
#   bash scripts/archive_session_to_z.sh 20261215_100837 Popper 902301
#
# Written after doing this by hand on 2026-12-10, -11 and -14. Two traps it exists
# to stop repeating:
#
#   1. MSYS2_ARG_CONV_EXCL='*' is REQUIRED for robocopy -- without it the shell
#      rewrites /E into a path and the copy dies with "Invalid Parameter #3 : E:/".
#      But it also stops Git Bash rewriting /f/... into F:/... for every other
#      Windows program, so on 2026-12-14 the Din8 count died with FileNotFoundError
#      on a path that plainly existed. Python therefore gets a drive path built by
#      winpath(), never the POSIX one.
#   2. A liveness check that silently always says GONE would wave a dead run
#      through. It is proved against a name that cannot be running before it is
#      trusted to gate anything.
export MSYS2_ARG_CONV_EXCL='*'

SID=$1
RAT=$2
CAMFRAMES=$3
if [ -z "$SID" ] || [ -z "$RAT" ]; then
  echo "usage: bash scripts/archive_session_to_z.sh <session_id> <rat> [camera_frames]" >&2
  exit 2
fi

SRC=/f/Gil/$RAT/$SID.rec
DST=/z/Gil/$RAT/$SID.rec
PY=C:/Users/Adam/anaconda3/envs/phy2_ky/python.exe
OUT=${SCRATCH:-outputs}

# /f/Gil/x -> F:/Gil/x, for the Windows programs the ARG_CONV_EXCL above shields.
winpath() {
  printf '%s' "$1" | sed 's|^/\([a-zA-Z]\)/|\U\1:/|'
}

running() {
  powershell.exe -NoProfile -Command \
    "if (Get-Process -Name $1 -ErrorAction SilentlyContinue) { 'ALIVE' } else { 'GONE' }" \
    2>/dev/null | tr -d '\r'
}

if [ "$(running nosuchproc_xyz)" != "GONE" ]; then
  echo "the liveness check is broken -- a name that cannot be running reads ALIVE. Stopping." >&2
  exit 1
fi
echo "liveness check proved: a name that cannot be running reads GONE"

if [ ! -d "$SRC" ]; then
  echo "no such session on F: $SRC" >&2
  exit 1
fi

# --- phase 1: is it still recording? ------------------------------------------
# Trodes holds the .rec open and grows it. Two reads a minute apart that match
# mean the recording has stopped.
echo ""
echo "=== phase 1: waiting for the recording to stop ==="
prev=-1
while : ; do
  now=$(stat -c %s "$SRC/$SID.rec" 2>/dev/null || echo 0)
  if [ "$now" = "$prev" ]; then
    printf '  %s  .rec steady at %.1f GB -- recording has stopped\n' \
      "$(date +%H:%M:%S)" "$(echo "$now" | awk '{print $1/1073741824}')"
    break
  fi
  printf '  %s  .rec %.1f GB (+%.0f MB/min)  F free %s\n' \
    "$(date +%H:%M:%S)" \
    "$(echo "$now" | awk '{print $1/1073741824}')" \
    "$(echo "$now $prev" | awk '{if ($2 < 0) print 0; else print ($1-$2)/1048576}')" \
    "$(df -h /f | tail -1 | awk '{print $4}')"
  prev=$now
  sleep 60
done

# --- phase 2: the export -------------------------------------------------------
echo ""
echo "=== phase 2: waiting for trodesexport ==="
waited=0
while [ "$(running trodesexport)" = "GONE" ]; do
  if [ -f "$SRC/$SID.kilosort/$SID.probe1.dat" ]; then
    echo "  probe1.dat is already there and no export is running -- going on"
    break
  fi
  waited=$((waited + 1))
  if [ "$waited" -gt 180 ]; then
    echo "  3 hours and no export has started. Nothing copied; F untouched." >&2
    exit 1
  fi
  sleep 60
done
if [ "$(running trodesexport)" = "ALIVE" ]; then
  echo "  trodesexport ALIVE at $(date +%H:%M:%S)"
  while [ "$(running trodesexport)" = "ALIVE" ]; do
    sleep 60
    printf '  %s  F free %s  extracted so far %s\n' \
      "$(date +%H:%M:%S)" \
      "$(df -h /f | tail -1 | awk '{print $4}')" \
      "$(du -sh "$SRC/$SID.kilosort" 2>/dev/null | awk '{print $1}')"
  done
  echo "  trodesexport exited at $(date +%H:%M:%S)"
fi

echo ""
echo "=== what the export produced ==="
du -sh "$SRC"
for d in "$SRC"/*/; do [ -d "$d" ] && printf '  %s\n' "$(du -sh "$d" 2>/dev/null)"; done
df -h /f | tail -1

# --- phase 3: Din8 -------------------------------------------------------------
echo ""
echo "=== Din8: camera pulses as Trodes saw them ==="
DIN8="$SRC/$SID.DIO/$SID.dio_Controller_Din8.dat"
if [ -f "$DIN8" ]; then
  W=$(winpath "$DIN8")
  "$PY" scripts/count_din8_pulses.py "$W" $CAMFRAMES 2>&1
  echo ""
  echo "--- were there breaks? (long silences in the pulse train) ---"
  "$PY" scripts/split_din8_blocks.py "$W" 2>&1
else
  echo "no Din8 file at $DIN8 -- this session has no camera pulse train"
fi

# --- phase 4: copy and verify --------------------------------------------------
echo ""
echo "=== robocopy $(date +%H:%M:%S) ==="
robocopy "$(winpath "$SRC" | tr '/' '\\')" "$(winpath "$DST" | tr '/' '\\')" \
  /E /COPY:DAT /DCOPY:DAT /R:2 /W:5 /NP /NFL /NDL /MT:8
rc=$?
echo "robocopy exit $rc at $(date +%H:%M:%S)   (0-7 is success; 8+ is failure)"
if [ "$rc" -ge 8 ]; then
  echo "COPY FAILED -- F untouched, nothing to verify"
  exit 1
fi

echo ""
echo "=== verify: file list and sizes ==="
( cd "$SRC" && find . -type f -printf "%P %s\n" | sort ) > "$OUT/arch_f_$SID.txt"
( cd "$DST" && find . -type f -printf "%P %s\n" | sort ) > "$OUT/arch_z_$SID.txt"
echo "F: $(wc -l < "$OUT/arch_f_$SID.txt") files, $(awk '{s+=$NF} END {printf "%.1f GB", s/1073741824}' "$OUT/arch_f_$SID.txt")"
echo "Z: $(wc -l < "$OUT/arch_z_$SID.txt") files, $(awk '{s+=$NF} END {printf "%.1f GB", s/1073741824}' "$OUT/arch_z_$SID.txt")"
if diff "$OUT/arch_f_$SID.txt" "$OUT/arch_z_$SID.txt" > "$OUT/arch_diff_$SID.txt"; then
  echo "LIST OK -- same names, same sizes"
else
  echo "LIST MISMATCH:"
  cat "$OUT/arch_diff_$SID.txt"
  echo "NOT VERIFIED -- F stays"
  exit 1
fi

echo ""
echo "=== verify: full sha256 on every file under 2 GB ==="
ok=1
nsmall=0
for rel in $(awk '$NF < 2147483648 {print $1}' "$OUT/arch_f_$SID.txt"); do
  a=$(sha256sum "$SRC/$rel" | cut -d' ' -f1)
  b=$(sha256sum "$DST/$rel" | cut -d' ' -f1)
  if [ "$a" != "$b" ]; then echo "  MISMATCH $rel"; ok=0; fi
  nsmall=$((nsmall + 1))
done
echo "  $nsmall file(s) hashed whole"

echo ""
echo "=== verify: first and last 256 MB of every file over 2 GB ==="
for rel in $(awk '$NF >= 2147483648 {print $1}' "$OUT/arch_f_$SID.txt"); do
  sz=$(stat -c %s "$SRC/$rel")
  off=$(( (sz - 268435456) / 1048576 ))
  for part in "0 head" "$off tail"; do
    set -- $part
    a=$(dd if="$SRC/$rel" bs=1M skip=$1 count=256 2>/dev/null | sha256sum | cut -d' ' -f1)
    b=$(dd if="$DST/$rel" bs=1M skip=$1 count=256 2>/dev/null | sha256sum | cut -d' ' -f1)
    if [ "$a" = "$b" ]; then echo "  $2 match  $rel"; else echo "  $2 MISMATCH  $rel"; ok=0; fi
  done
done

echo ""
if [ "$ok" = 1 ]; then
  echo "VERIFIED -- the Z copy is complete and safe to clear F:/Gil/$RAT/$SID.rec"
else
  echo "NOT VERIFIED -- F stays"
  exit 1
fi
