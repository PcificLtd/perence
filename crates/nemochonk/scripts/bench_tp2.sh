#!/usr/bin/env bash
# Equal-config TP1 vs TP2 benchmark matrix for Perence NemoChonk.
# TP2 prefers round-6 tp2-replicated-all shards
# (spark-1990: .../tp2-replicated-all/rank0.ncbin,
#  spark-0799: ...-tp2-replicated-all/rank1.ncbin) and falls back to round-5
# tp2-replicated shards when new shards are not ready.
# TP2 uses PERENCE_TP_AR_CHUNK_KIB=8192 (BENCH_TP_AR_CHUNK_KIB overrides).
# TP2_SHARD_SET=auto|all|replicated overrides shard set selection.
#
# For each config (prefill chunk 512, prefill chunk 2048, and an optional
# PERENCE_TP_PROFILE=1 run at chunk 2048) this runs the existing parity
# harness (--verify-parity), which measures:
#   - boot ready_s / weights_load_s
#   - MTP OFF C1 and MTP ON (depth=3) C1 decode tok/s + lossless exactness
#   - 256-token C=1 MTP OFF and MTP d1/d2/d3 sweeps
#   - 2048-token prefill latency/tok/s (split by --max-prefill-chunk)
#   - C=4/8/16/32/64 aggregated decode tok/s
#   - parity digest
# If @serving's --bench-only flag is present in main.rs the script passes
# --verify-parity --bench-only (skips the 3-prompt logit parity loop/digest but
# keeps all TPS/prefill/MTP/concurrency sweeps). BENCH_USE_BENCH_ONLY=0 forces
# the full parity harness with digest. Optional BENCH_CHUNK_SWEEP=512,1024,2048
# adds --bench-chunk-sweep.
#
# Logs are written on the Sparks to ~/tp2-bench-results/<timestamp>/ and
# fetched locally to /tmp/perence-tp2-bench-results/<timestamp>/.
#
# Usage:
#   ./bench_tp2.sh [--build] [--ts LABEL] [--only tp1|tp2]
# Env:
#   BENCH_STOP_LIVE=1 (default) stop our own live service on 18605 first
#   BENCH_STOP_LIVE=0 keep live service (requires enough free UMA; not recommended)
#   BENCH_ALLOW_OTHER=1 allow other workers' perence-nemochonk processes to run concurrently
#   BENCH_PROFILE_RUN=0 skip the PERENCE_TP_PROFILE=1 pair
#   BENCH_RUN_TIMEOUT=300 per-run timeout seconds
#   BENCH_TP_PORT=18765 TP ring port (follower control = port+1)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_SRC="${TP2_LOCAL_SRC:-$(cd "$SCRIPT_DIR/.." && pwd)}"
LOCAL_STATE="${TP2_LIVE_LOCAL_STATE:-/tmp/perence-tp2-live}"
mkdir -p "$LOCAL_STATE"

DO_BUILD=0
TS=""
ONLY="both"
while [ $# -gt 0 ]; do
  case "$1" in
    --build) DO_BUILD=1; shift ;;
    --ts) TS="${2:-}"; shift 2 ;;
    --only) ONLY="${2:-both}"; shift 2 ;;
    --only=*) ONLY="${1#*=}"; shift ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [ -z "$TS" ]; then TS="$(date +%Y%m%d-%H%M%S)"; fi
case "$ONLY" in tp1|tp2|both) ;; *) echo "--only must be tp1, tp2 or both" >&2; exit 2 ;; esac

LIVE_PORT="${LIVE_PORT:-18605}"
TP_PORT="${BENCH_TP_PORT:-18765}"
TP_CTRL_PORT=$((TP_PORT + 1))
RUN_TIMEOUT="${BENCH_RUN_TIMEOUT:-300}"
R0_DIR_NAME="perence-nemochonk-tp2"
R1_DIR_NAME="perence-nemochonk-tp2"
MODEL0_REL="models/NemoChonk-Nano-95B-A7B-NVFP4"
ALL_MODEL1_REL="models/NemoChonk-Nano-95B-A7B-NVFP4-tp2-replicated-all"
ALL_RANK0_REL="$MODEL0_REL/tp2-replicated-all/rank0.ncbin"
ALL_RANK1_REL="$ALL_MODEL1_REL/rank1.ncbin"
ALL_RANK1_SRC_REL="$MODEL0_REL/tp2-replicated-all/rank1.ncbin"
REP_MODEL1_REL="models/NemoChonk-Nano-95B-A7B-NVFP4-tp2-replicated"
REP_RANK0_REL="$MODEL0_REL/tp2-replicated/rank0.ncbin"
REP_RANK1_REL="$REP_MODEL1_REL/rank1.ncbin"
REP_RANK1_SRC_REL="$MODEL0_REL/tp2-replicated/rank1.ncbin"
MODEL1_REL=""
RANK0_SHARD_REL=""
RANK1_SHARD_REL=""
SHARD_SET_REQ="${TP2_SHARD_SET:-auto}"
TP_AR_CHUNK_KIB="${BENCH_TP_AR_CHUNK_KIB:-8192}"
R0_OUT_REL="tp2-bench-results/$TS"
R1_OUT_REL="tp2-bench-results/$TS"
LOCAL_OUT="${TP2_BENCH_LOCAL_DIR:-/tmp/perence-tp2-bench-results}/$TS"
mkdir -p "$LOCAL_OUT/1990" "$LOCAL_OUT/0799"

ssh0() { ssh -o ConnectTimeout=10 -o ServerAliveInterval=10 -o BatchMode=yes spark-1990 "$@"; }
ssh1() { ssh -o ConnectTimeout=10 -o ServerAliveInterval=10 -o BatchMode=yes -o HostName=100.104.112.120 spark-0799 "$@"; }

CURRENT_R1_PID=""
cleanup_bench() {
  if [ -n "${CURRENT_R1_PID:-}" ]; then
    ssh1 "pid='$CURRENT_R1_PID'; cmd=\$(ps -p \$pid -o args= 2>/dev/null || true); case \"\$cmd\" in *perence-nemochonk*) kill -TERM \$pid 2>/dev/null || true; sleep 0.5; kill -KILL \$pid 2>/dev/null || true;; esac" >/dev/null 2>&1 || true
    CURRENT_R1_PID=""
  fi
}
trap cleanup_bench EXIT INT TERM

echo "== Perence TP2 bench matrix ts=$TS $(date -u +%Y-%m-%dT%H:%M:%SZ) =="

# Stop our own live service first (unless told otherwise). Never kills others.
if [ "${BENCH_STOP_LIVE:-1}" = "1" ]; then
  "$SCRIPT_DIR/stop_tp2_live.sh" --quiet || true
fi

# Optional build/sync of current source.
if [ "$DO_BUILD" -eq 1 ]; then
  "$SCRIPT_DIR/start_tp2_live.sh" --build-only
fi

# Verify build artifacts exist (auto build if missing).
NEED_BUILD=0
for h in 0 1; do
  if [ "$h" = "0" ]; then
    ssh0 'test -x "$HOME/perence-nemochonk-tp2/target/release/perence-nemochonk" && test -f "$HOME/perence-nemochonk-tp2/target/nemochonk_sm121a.cubin" && test -f "$HOME/perence-nemochonk-tp2/target/nemochonk_sm121a_tp2.cubin" && test -f "$HOME/perence-nemochonk-tp2/target/tp_allreduce_sm121a.cubin"' || NEED_BUILD=1
  else
    ssh1 'test -x "$HOME/perence-nemochonk-tp2/target/release/perence-nemochonk" && test -f "$HOME/perence-nemochonk-tp2/target/nemochonk_sm121a_tp2.cubin" && test -f "$HOME/perence-nemochonk-tp2/target/tp_allreduce_sm121a.cubin"' || NEED_BUILD=1
  fi
done
if [ "$NEED_BUILD" -eq 1 ]; then
  echo "[bench] missing build artifacts on a Spark; running start_tp2_live.sh --build-only"
  "$SCRIPT_DIR/start_tp2_live.sh" --build-only
fi

# Refuse to benchmark while other perence-nemochonk processes are running.
if [ "${BENCH_ALLOW_OTHER:-0}" != "1" ]; then
  other0="$(ssh0 "pgrep -af '[p]erence-nemochonk' || true" 2>/dev/null || true)"
  other1="$(ssh1 "pgrep -af '[p]erence-nemochonk' || true" 2>/dev/null || true)"
  if [ -n "$other0" ] || [ -n "$other1" ]; then
    echo "ERROR: other perence-nemochonk processes are running (would distort benchmarks):" >&2
    [ -n "$other0" ] && echo "  spark-1990: $other0" >&2
    [ -n "$other1" ] && echo "  spark-0799: $other1" >&2
    echo "Wait for them to finish, or set BENCH_ALLOW_OTHER=1 to run anyway." >&2
    exit 1
  fi
fi

R0_HOME="$(ssh0 'echo "$HOME"')"
R1_HOME="$(ssh1 'echo "$HOME"')"
# Resolve shard set (round-6 all preferred, round-5 replicated fallback).
case "$SHARD_SET_REQ" in auto|all|replicated) ;; *) echo "ERROR: TP2_SHARD_SET must be auto, all or replicated" >&2; exit 2 ;; esac
new_r0=0; new_r1_src=0; new_r1_dst=0
ssh0 "test -s \"\$HOME/$ALL_RANK0_REL\"" && new_r0=1 || true
ssh0 "test -s \"\$HOME/$ALL_RANK1_SRC_REL\"" && new_r1_src=1 || true
ssh1 "test -s \"\$HOME/$ALL_RANK1_REL\"" && new_r1_dst=1 || true
# Copy new rank1 to 0799 if needed (memory/disk guard, atomic tmp+mv, metadata).
if [ "$new_r0" -eq 1 ] && [ "$new_r1_dst" -eq 0 ] && [ "$new_r1_src" -eq 1 ]; then
  echo "[bench] copying round-6 rank1 shard to spark-0799:~/$(basename "$ALL_MODEL1_REL")/rank1.ncbin"
  g_ok="$(ssh1 "a=\$(awk '/MemAvailable/{print \$2}' /proc/meminfo); f=\$(df -Pk \"\$HOME\" | awk 'NR==2{print \$4}'); echo \"\$a \$f\"")"
  g_a="$(echo "$g_ok" | awk '{print $1}')"; g_f="$(echo "$g_ok" | awk '{print $2}')"
  if [ "$g_a" -lt 60000000 ] || [ "$g_f" -lt 36700160 ]; then echo "ERROR: 0799 insufficient memory/disk for rank1 copy (MemAvailable_kB=$g_a free_kB=$g_f)" >&2; exit 1; fi
  ssh1 "mkdir -p \"\$HOME/$ALL_MODEL1_REL\""
  ssh0 "cat \"\$HOME/$ALL_RANK1_SRC_REL\"" | ssh1 "cat > \"\$HOME/$ALL_RANK1_REL.tmp\" && mv -f \"\$HOME/$ALL_RANK1_REL.tmp\" \"\$HOME/$ALL_RANK1_REL\""
  for meta in params.json tekken.json; do
    if ! ssh1 "test -s \"\$HOME/$ALL_MODEL1_REL/$meta\""; then
      ssh0 "cat \"\$HOME/$MODEL0_REL/$meta\"" | ssh1 "cat > \"\$HOME/$ALL_MODEL1_REL/$meta\""
    fi
  done
  new_r1_dst=1
fi
old_r0=0; old_r1_src=0; old_r1_dst=0
ssh0 "test -s \"\$HOME/$REP_RANK0_REL\"" && old_r0=1 || true
ssh0 "test -s \"\$HOME/$REP_RANK1_SRC_REL\"" && old_r1_src=1 || true
ssh1 "test -s \"\$HOME/$REP_RANK1_REL\"" && old_r1_dst=1 || true
SELECTED_SET=""
if [ "$SHARD_SET_REQ" = "all" ]; then
  if [ "$new_r0" -eq 1 ] && [ "$new_r1_dst" -eq 1 ]; then SELECTED_SET="all"; else echo "ERROR: TP2_SHARD_SET=all but round-6 shards not ready (r0=$new_r0 r1_0799=$new_r1_dst)" >&2; exit 1; fi
elif [ "$SHARD_SET_REQ" = "replicated" ]; then
  if [ "$old_r0" -eq 1 ] && [ "$old_r1_dst" -eq 1 ]; then SELECTED_SET="replicated"; else echo "ERROR: TP2_SHARD_SET=replicated but round-5 shards missing" >&2; exit 1; fi
else
  if [ "$new_r0" -eq 1 ] && [ "$new_r1_dst" -eq 1 ]; then SELECTED_SET="all"
  elif [ "$new_r0" -eq 1 ] || [ "$new_r1_src" -eq 1 ] || [ "$new_r1_dst" -eq 1 ]; then echo "ERROR: round-6 tp2-replicated-all shards partially present (r0=$new_r0 r1_1990=$new_r1_src r1_0799=$new_r1_dst)" >&2; exit 1
  elif [ "$old_r0" -eq 1 ] && [ "$old_r1_dst" -eq 1 ]; then SELECTED_SET="replicated"; echo "[bench] NOTE: round-6 shards not ready; using round-5 tp2-replicated fallback"
  else echo "ERROR: no usable TP2 shard set on Sparks" >&2; exit 1; fi
fi
if [ "$SELECTED_SET" = "all" ]; then
  MODEL1_REL="$ALL_MODEL1_REL"; RANK0_SHARD_REL="$ALL_RANK0_REL"; RANK1_SHARD_REL="$ALL_RANK1_REL"
  SHARD_SET_LABEL="tp2-replicated-all (round 6)"
else
  MODEL1_REL="$REP_MODEL1_REL"; RANK0_SHARD_REL="$REP_RANK0_REL"; RANK1_SHARD_REL="$REP_RANK1_REL"
  SHARD_SET_LABEL="tp2-replicated (round 5 fallback)"
fi
echo "[bench] shard set: $SHARD_SET_LABEL"
ssh0 "mkdir -p \"\$HOME/$R0_OUT_REL\""
ssh1 "mkdir -p \"\$HOME/$R1_OUT_REL\""
echo "$SHARD_SET_LABEL" > "$LOCAL_OUT/shard_set.txt"

sample_host() {
  local runner="$1" out_rel="$2" tag="$3"
  "$runner" "bash -s -- '$tag' '$out_rel'" <<'REMOTE'
set -e
tag="$1"; out_rel="$2"
mkdir -p "$HOME/$out_rel"
{
  echo "=== host=$(hostname) time=$(date -u +%Y-%m-%dT%H:%M:%SZ) tag=$tag ==="
  free -h
  awk '/MemAvailable/{printf "MemAvailable_kB %s (%d MiB)\n", $2, $2/1024}' /proc/meminfo
  df -h "$HOME" | tail -1
} >> "$HOME/$out_rel/mem_disk.log"
REMOTE
}
sample_host ssh0 "$R0_OUT_REL" "start"
sample_host ssh1 "$R1_OUT_REL" "start"

# Detect @serving's --bench-only support in the built CLI. It is a modifier
# used together with --verify-parity: it skips the 3-prompt logit parity loop
# (and digest) but still runs all TPS/prefill/concurrency/MTP sweeps. Set
# BENCH_USE_BENCH_ONLY=0 to force the full parity harness with digest.
USE_BENCH_ONLY="${BENCH_USE_BENCH_ONLY:-auto}"
PARITY_FLAG="--verify-parity"
if [ "$USE_BENCH_ONLY" != "0" ]; then
  if grep -q '"--bench-only"' "$LOCAL_SRC/perence-nemochonk/src/main.rs" 2>/dev/null; then
    PARITY_FLAG="--verify-parity --bench-only"
    if [ -n "${BENCH_CHUNK_SWEEP:-}" ]; then
      PARITY_FLAG="$PARITY_FLAG --bench-chunk-sweep $BENCH_CHUNK_SWEEP"
    fi
  else
    if [ "$USE_BENCH_ONLY" = "1" ]; then
      echo "[bench] WARNING: --bench-only requested but not present in main.rs; using full --verify-parity"
    fi
  fi
fi
echo "[bench] harness flags: $PARITY_FLAG"

run_tp1_config() {
  local chunk="$1" profile="$2"
  local tag="tp1_c${chunk}_p${profile}"
  local log_name="${tag}.log"
  local envp=""
  if [ "$profile" = "1" ]; then envp="PERENCE_TP_PROFILE=1"; fi
  echo "[bench] TP1 chunk=$chunk profile=$profile"
  sample_host ssh0 "$R0_OUT_REL" "before_$tag"
  cat > "$LOCAL_STATE/run_tp1.sh" <<REMOTE
set -u
export PATH="\$HOME/.cargo/bin:\$PATH"
cd "\$HOME/$R0_DIR_NAME"
log="\$HOME/$R0_OUT_REL/$log_name"
echo "[bench] TP1 start \$(date -u +%Y-%m-%dT%H:%M:%SZ) chunk=$chunk profile=$profile" > "\$log"
start=\$(date +%s)
env $envp timeout --signal=TERM ${RUN_TIMEOUT}s ./target/release/perence-nemochonk \
  --ncbin "\$HOME/$MODEL0_REL/nemochonk_nano_95b_nvfp4.ncbin" \
  --cubin target/nemochonk_sm121a.cubin \
  --tekken "\$HOME/$MODEL0_REL/tekken.json" \
  --max-concurrent-slots 64 --max-prefill-chunk $chunk $PARITY_FLAG >> "\$log" 2>&1
rc=\$?
end=\$(date +%s)
echo "BENCH_RC=\$rc" >> "\$log"
echo "BENCH_WALL_S=\$((end-start))" >> "\$log"
exit 0
REMOTE
  ssh0 'bash -s' < "$LOCAL_STATE/run_tp1.sh" || true
  sample_host ssh0 "$R0_OUT_REL" "after_$tag"
}

run_tp2_config() {
  local chunk="$1" profile="$2"
  local tag="tp2_c${chunk}_p${profile}"
  local log_name="${tag}.log"
  local r1_log="rank1_c${chunk}_p${profile}.log"
  local envp="PERENCE_TP_AR_CHUNK_KIB=$TP_AR_CHUNK_KIB"
  if [ "$profile" = "1" ]; then envp="$envp PERENCE_TP_PROFILE=1"; fi
  echo "[bench] TP2 chunk=$chunk profile=$profile ar_chunk_kib=$TP_AR_CHUNK_KIB"
  sample_host ssh0 "$R0_OUT_REL" "before_$tag"
  sample_host ssh1 "$R1_OUT_REL" "before_$tag"

  cat > "$LOCAL_STATE/start_bench_rank1.sh" <<REMOTE
set -euo pipefail
cd "\$HOME/$R1_DIR_NAME"
mkdir -p "\$HOME/$R1_OUT_REL"
log="\$HOME/$R1_OUT_REL/$r1_log"
echo "[bench] rank1 follower start \$(date -u +%Y-%m-%dT%H:%M:%SZ) chunk=$chunk profile=$profile" > "\$log"
nohup env $envp ./target/release/perence-nemochonk \
  --tp-size 2 --tp-rank 1 --tp-ip 10.10.2.2 --tp-peer 10.10.2.1 --tp-port $TP_PORT \
  --tp-rdma-dev auto --tp-cubin target/tp_allreduce_sm121a.cubin --tp-follower \
  --ncbin "\$HOME/$RANK1_SHARD_REL" --cubin target/nemochonk_sm121a_tp2.cubin \
  --tekken "\$HOME/$MODEL1_REL/tekken.json" \
  --max-concurrent-slots 64 --max-prefill-chunk $chunk >> "\$log" 2>&1 < /dev/null &
echo \$! > "\$HOME/$R1_OUT_REL/rank1.pid"
REMOTE
  ssh1 'bash -s' < "$LOCAL_STATE/start_bench_rank1.sh"
  CURRENT_R1_PID="$(ssh1 "cat \"\$HOME/$R1_OUT_REL/rank1.pid\"" | tr -d '[:space:]')"
  set +e
  # Rank1 blocks in TpCollective::connect waiting for rank0 on the TP port; the
  # mirror control port is only bound after rank0 joins the handshake. Wait for
  # the follower to finish loading weights and reach the TP connect point.
  R1_WAIT="$(ssh1 "pid=\$(cat \"\$HOME/$R1_OUT_REL/rank1.pid\"); for i in \$(seq 1 160); do if ! kill -0 \"\$pid\" 2>/dev/null; then echo RANK1_DIED; exit 2; fi; if grep -q 'connecting TP collective' \"\$HOME/$R1_OUT_REL/$r1_log\" 2>/dev/null; then echo RANK1_TP_READY; exit 0; fi; sleep 0.25; done; echo RANK1_TIMEOUT; exit 3" 2>&1)"
  local r1_rc=$?
  set -e
  if [ "$r1_rc" -ne 0 ]; then
    echo "ERROR: TP2 $tag rank1 follower failed to start ($R1_WAIT)" >&2
    ssh1 "tail -n 40 \"\$HOME/$R1_OUT_REL/$r1_log\"" >&2 || true
    cleanup_bench
    return 1
  fi

  cat > "$LOCAL_STATE/run_tp2.sh" <<REMOTE
set -u
export PATH="\$HOME/.cargo/bin:\$PATH"
cd "\$HOME/$R0_DIR_NAME"
log="\$HOME/$R0_OUT_REL/$log_name"
echo "[bench] TP2 start \$(date -u +%Y-%m-%dT%H:%M:%SZ) chunk=$chunk profile=$profile" > "\$log"
start=\$(date +%s)
env $envp timeout --signal=TERM ${RUN_TIMEOUT}s ./target/release/perence-nemochonk \
  --tp-size 2 --tp-rank 0 --tp-ip 10.10.2.1 --tp-peer 10.10.2.2 --tp-port $TP_PORT \
  --tp-rdma-dev auto --tp-cubin target/tp_allreduce_sm121a.cubin \
  --ncbin "\$HOME/$RANK0_SHARD_REL" --cubin target/nemochonk_sm121a_tp2.cubin \
  --tekken "\$HOME/$MODEL0_REL/tekken.json" \
  --max-concurrent-slots 64 --max-prefill-chunk $chunk $PARITY_FLAG >> "\$log" 2>&1
rc=\$?
end=\$(date +%s)
echo "BENCH_RC=\$rc" >> "\$log"
echo "BENCH_WALL_S=\$((end-start))" >> "\$log"
exit 0
REMOTE
  ssh0 'bash -s' < "$LOCAL_STATE/run_tp2.sh" || true

  # Wait for follower to exit on EOF/Shutdown; terminate only our pid if stuck.
  ssh1 "pid=\$(cat \"\$HOME/$R1_OUT_REL/rank1.pid\" 2>/dev/null || true); if [ -n \"\$pid\" ]; then if kill -0 \"\$pid\" 2>/dev/null; then for i in \$(seq 1 20); do kill -0 \"\$pid\" 2>/dev/null || break; sleep 0.5; done; fi; if kill -0 \"\$pid\" 2>/dev/null; then cmd=\$(ps -p \"\$pid\" -o args= 2>/dev/null || true); case \"\$cmd\" in *perence-nemochonk*) echo 'rank1 still alive after rank0 exit, sending SIGTERM'; kill -TERM \"\$pid\" 2>/dev/null || true; sleep 1; kill -KILL \"\$pid\" 2>/dev/null || true;; esac; fi; fi" || true
  CURRENT_R1_PID=""
  sample_host ssh0 "$R0_OUT_REL" "after_$tag"
  sample_host ssh1 "$R1_OUT_REL" "after_$tag"
}

CONFIGS=("512:0" "2048:0")
if [ "${BENCH_PROFILE_RUN:-1}" = "1" ]; then
  CONFIGS+=("2048:1")
fi

for cfg in "${CONFIGS[@]}"; do
  chunk="${cfg%%:*}"
  profile="${cfg##*:}"
  if [ "$ONLY" = "both" ] || [ "$ONLY" = "tp1" ]; then
    run_tp1_config "$chunk" "$profile" || true
  fi
  if [ "$ONLY" = "both" ] || [ "$ONLY" = "tp2" ]; then
    run_tp2_config "$chunk" "$profile" || echo "[bench] WARNING: TP2 config $cfg failed (see logs)" >&2
  fi
done

# Fetch logs from both hosts.
echo "[bench] fetching logs"
RSH0="ssh -o ConnectTimeout=10 -o BatchMode=yes"
RSH1="ssh -o ConnectTimeout=10 -o BatchMode=yes -o HostName=100.104.112.120"
rsync -az -e "$RSH0" "spark-1990:$R0_HOME/$R0_OUT_REL/" "$LOCAL_OUT/1990/" || true
rsync -az -e "$RSH1" "spark-0799:$R1_HOME/$R1_OUT_REL/" "$LOCAL_OUT/0799/" || true
# Mirror rank1 logs into the 1990 results dir as well.
for f in "$LOCAL_OUT/0799"/rank1_*.log; do
  if [ -f "$f" ]; then
    ssh0 "cat > \"\$HOME/$R0_OUT_REL/$(basename "$f")\"" < "$f" || true
  fi
done
ssh0 "cat > \"\$HOME/$R0_OUT_REL/mem_disk_0799.log\"" < "$LOCAL_OUT/0799/mem_disk.log" || true

# Parse logs into summary.txt / summary.tsv.
cat > "$LOCAL_STATE/parse_bench.py" <<'PY'
import glob
import os
import re
import sys

log_dir, out_txt, out_tsv = sys.argv[1], sys.argv[2], sys.argv[3]

def parse_log(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    m = {}
    m["rc"] = None
    rm = re.search(r"BENCH_RC=(\d+)", text)
    if rm:
        m["rc"] = int(rm.group(1))
    dm = re.search(r"verify_parity_digest=([0-9a-fA-F]+)", text)
    m["digest"] = dm.group(1) if dm else None
    bm = re.search(r"ready_s\s*[:=]\s*([0-9.]+)", text)
    m["ready_s"] = float(bm.group(1)) if bm else None
    wm = re.search(r"weights_load_s\s*[:=]\s*([0-9.]+)", text)
    m["weights_s"] = float(wm.group(1)) if wm else None
    off = re.search(r"MTP OFF:\s*(\d+) tokens in ([0-9.]+)s = ([0-9.]+) tok/s", text)
    m["mtp_off_tps"] = float(off.group(3)) if off else None
    on = re.search(r"MTP ON \(depth=3\):\s*(\d+) tokens in ([0-9.]+)s = ([0-9.]+) tok/s.*?LOSSLESS_EXACT_MATCH=(\w+)", text)
    m["mtp_on_tps"] = float(on.group(3)) if on else None
    m["mtp_on_exact"] = on.group(4) if on else None
    off256 = re.search(r"^\s*MTP OFF:\s*(\d+) tok in ([0-9.]+)s = ([0-9.]+) tok/s", text, re.M)
    m["off256_tps"] = float(off256.group(3)) if off256 else None
    pf = re.search(r"Prefill 2048 tok:\s*([0-9.]+) ms \(([0-9.]+) tok/s\)", text)
    m["prefill_ms"] = float(pf.group(1)) if pf else None
    m["prefill_tps"] = float(pf.group(2)) if pf else None
    cvals = {}
    for cm in re.finditer(r"C=\s*(\d+):\s*agg=\s*([0-9.]+) tok/s", text):
        cvals[int(cm.group(1))] = float(cm.group(2))
    m["c_sweep"] = cvals
    m["profile_lines"] = [ln.strip() for ln in text.splitlines() if "[TP_PROFILE]" in ln]
    return m

rows = []
profiles = []
for path in sorted(glob.glob(os.path.join(log_dir, "tp*.log"))):
    base = os.path.basename(path)
    nm = re.match(r"(tp[12])_c(\d+)_p(\d+)\.log$", base)
    if not nm:
        continue
    kind, chunk, profile = nm.group(1), int(nm.group(2)), int(nm.group(3))
    m = parse_log(path)
    m.update({"kind": kind, "chunk": chunk, "profile": profile, "file": base})
    rows.append(m)
    if m["profile_lines"]:
        profiles.append((base, m["profile_lines"]))

header = (
    f"{'config':<16} {'rc':>3} {'ready_s':>7} {'weights_s':>9} {'prefill_ms':>10} {'prefill_tps':>11} "
    f"{'mtp_off_tps':>11} {'mtp_on_tps':>10} {'off256_tps':>10} {'C4':>7} {'C8':>7} {'C16':>7} {'C32':>7} {'C64':>7} {'digest':<12}"
)
lines = [header]
tsv = ["config\trc\tready_s\tweights_load_s\tprefill_2048_ms\tprefill_2048_tps\tmtp_off_c1_tps\tmtp_on_d3_tps\tmtp_on_exact\toff256_c1_tps\tc4_tps\tc8_tps\tc16_tps\tc32_tps\tc64_tps\tdigest"]

def fmt(v, spec=".2f"):
    return "-" if v is None else format(v, spec)

for m in rows:
    name = f"{m['kind']}_c{m['chunk']}_p{m['profile']}"
    c = m["c_sweep"]
    lines.append(
        f"{name:<16} {str(m['rc']):>3} {fmt(m['ready_s']):>7} {fmt(m['weights_s']):>9} "
        f"{fmt(m['prefill_ms'], '.1f'):>10} {fmt(m['prefill_tps'], '.1f'):>11} "
        f"{fmt(m['mtp_off_tps']):>11} {fmt(m['mtp_on_tps']):>10} {fmt(m['off256_tps']):>10} "
        f"{fmt(c.get(4)):>7} {fmt(c.get(8)):>7} {fmt(c.get(16)):>7} {fmt(c.get(32)):>7} {fmt(c.get(64)):>7} {str(m['digest']):<12}"
    )
    tsv.append(
        "\t".join(
            [
                name,
                str(m["rc"]),
                fmt(m["ready_s"], ".3f"),
                fmt(m["weights_s"], ".3f"),
                fmt(m["prefill_ms"], ".1f"),
                fmt(m["prefill_tps"], ".1f"),
                fmt(m["mtp_off_tps"]),
                fmt(m["mtp_on_tps"]),
                str(m["mtp_on_exact"]),
                fmt(m["off256_tps"]),
                fmt(c.get(4)),
                fmt(c.get(8)),
                fmt(c.get(16)),
                fmt(c.get(32)),
                fmt(c.get(64)),
                str(m["digest"]),
            ]
        )
    )

if not rows:
    lines.append("(no benchmark logs found)")

lines.append("")
lines.append("Notes: TP1 runs on spark-1990 single-node ncbin/cubin; TP2 runs rank0 on spark-1990 + rank1 follower on spark-0799 with TP2 cubin and round-6 tp2-replicated-all shards when available (else tp2-replicated fallback), PERENCE_TP_AR_CHUNK_KIB=8192.")
lines.append("MTP ON = depth 3 non-adaptive C1 64-token decode; off256 = 256-token C1 MTP OFF decode; prefill_2048 = parity harness 2048-token prefill.")
if profiles:
    lines.append("")
    lines.append("TP_PROFILE excerpts (last 3 lines per config):")
    for base, plines in profiles:
        lines.append(f"--- {base} ({len(plines)} lines) ---")
        for ln in plines[-3:]:
            lines.append(ln)

with open(out_txt, "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
with open(out_tsv, "w", encoding="utf-8") as f:
    f.write("\n".join(tsv) + "\n")
print("\n".join(lines))
PY
python3 "$LOCAL_STATE/parse_bench.py" "$LOCAL_OUT/1990" "$LOCAL_OUT/summary.txt" "$LOCAL_OUT/summary.tsv"

# Copy summary back to remote results dir.
ssh0 "cat > \"\$HOME/$R0_OUT_REL/summary.txt\"" < "$LOCAL_OUT/summary.txt" || true
ssh0 "cat > \"\$HOME/$R0_OUT_REL/summary.tsv\"" < "$LOCAL_OUT/summary.tsv" || true
ssh1 "cat > \"\$HOME/$R1_OUT_REL/summary.txt\"" < "$LOCAL_OUT/summary.txt" || true
ssh1 "cat > \"\$HOME/$R1_OUT_REL/summary.tsv\"" < "$LOCAL_OUT/summary.tsv" || true
ssh0 "cat > \"\$HOME/$R0_OUT_REL/shard_set.txt\"" < "$LOCAL_OUT/shard_set.txt" || true
ssh1 "cat > \"\$HOME/$R1_OUT_REL/shard_set.txt\"" < "$LOCAL_OUT/shard_set.txt" || true

# Final memory/disk snapshot.
sample_host ssh0 "$R0_OUT_REL" "end"
sample_host ssh1 "$R1_OUT_REL" "end"
echo "BENCH_DONE ts=$TS remote_spark-1990=~/tp2-bench-results/$TS remote_spark-0799=~/tp2-bench-results/$TS local=$LOCAL_OUT"
