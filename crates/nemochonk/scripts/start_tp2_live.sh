#!/usr/bin/env bash
# Build and start the Perence NemoChonk TP2 live service:
#   spark-0799 (10.10.2.2) : rank1 follower
#   spark-1990 (10.10.2.1) : rank0 leader, HTTP on 0.0.0.0:18605
# Shard set selection (round 6):
#   default auto: prefer new round-6 tp2-replicated-all shards
#     spark-1990: models/NemoChonk-Nano-95B-A7B-NVFP4/tp2-replicated-all/rank0.ncbin
#     spark-0799: models/NemoChonk-Nano-95B-A7B-NVFP4-tp2-replicated-all/rank1.ncbin
#   fallback: round-5 tp2-replicated shards when new shards are not ready
#     spark-1990: models/NemoChonk-Nano-95B-A7B-NVFP4/tp2-replicated/rank0.ncbin
#     spark-0799: models/NemoChonk-Nano-95B-A7B-NVFP4-tp2-replicated/rank1.ncbin
#   TP2_SHARD_SET=auto|all|replicated overrides selection.
# Uses PERENCE_TP_AR_CHUNK_KIB=8192.
#   Mac                    : ssh -L 18605:127.0.0.1:18605 spark-1990
#
# Usage:
#   ./start_tp2_live.sh              # sync + build + (re)start live + tunnel
#   ./start_tp2_live.sh --build-only # sync + build both Sparks, verify shards, exit
#   ./start_tp2_live.sh --no-stop    # do not stop an existing live service first
#
# Optional env:
#   LIVE_EXTRA_FLAGS="--mtp-depth 3"  extra args appended to rank0 (live)
#   LIVE_RANK0_EXTRA_FLAGS / LIVE_RANK1_EXTRA_FLAGS
#   PERENCE_TP_PROFILE=1, PERENCE_TP_AR_CHUNK_KIB=8192 (default), PERENCE_TP_REPLICATED_GROUPS=shared,dense,
#   PERENCE_PREFIX_CHECKPOINT_CHUNKS=..., PERENCE_MTP_MAX_DEPTH=..., PERENCE_TP_PROXY_CPU=...,
#   PERENCE_TP_READER_CPU=..., PERENCE_TP_PROXY_SPIN_US=..., PERENCE_TP_PROXY_SLEEP_US=...,
#   PERENCE_TP_RAILS=1, PERENCE_GPU_CPU=..., PERENCE_HTTP_CPUS=..., PERENCE_DIRECT_IO_READERS=...,
#   PERENCE_DIRECT_IO_CHUNK_MIB=..., PERENCE_BOOT_PRELOAD_GIB=..., PERENCE_WEIGHT_LOAD_MODE=...,
#   PERENCE_VMM_PREFETCH_CHUNK_MIB=..., PERENCE_TP_RDMA_DEV=..., PERENCE_TP_HANDSHAKE_TIMEOUT_SECS=...,
#   PERENCE_MTP_DEPTH=..., PERENCE_NO_MTP_ADAPTIVE=1, PERENCE_WARM_MAX_TOKENS=..., PERENCE_WARM_CHUNK_TOKENS=...
#   (all passed through to both ranks when exported)
#   LIVE_PORT (default 18605), LIVE_TP_PORT (default 18765), LIVE_MODEL (default NemoChonk-Nano-95B-A7B-NVFP4)
#   LIVE_MAX_SLOTS (default 64), LIVE_MAX_PREFILL_CHUNK (default 2048)
#   MIN_MEM_KB (default 60000000), MIN_FREE_GIB (default 35), LIVE_READY_TIMEOUT (default 60)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_SRC="${TP2_LOCAL_SRC:-$(cd "$SCRIPT_DIR/.." && pwd)}"
LOCAL_STATE="${TP2_LIVE_LOCAL_STATE:-/tmp/perence-tp2-live}"
mkdir -p "$LOCAL_STATE"

BUILD_ONLY=0
NO_STOP=0
NO_BUILD=0
for arg in "$@"; do
  case "$arg" in
    --build-only) BUILD_ONLY=1 ;;
    --no-stop) NO_STOP=1 ;;
    --no-build) NO_BUILD=1 ;;
    -h|--help) sed -n '2,39p' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

LIVE_PORT="${LIVE_PORT:-18605}"
LIVE_TP_PORT="${LIVE_TP_PORT:-18765}"
LIVE_TP_CTRL_PORT=$((LIVE_TP_PORT + 1))
LIVE_MODEL="${LIVE_MODEL:-NemoChonk-Nano-95B-A7B-NVFP4}"
LIVE_MAX_SLOTS="${LIVE_MAX_SLOTS:-64}"
LIVE_MAX_PREFILL_CHUNK="${LIVE_MAX_PREFILL_CHUNK:-2048}"
MIN_MEM_KB="${MIN_MEM_KB:-60000000}"
MIN_FREE_GIB="${MIN_FREE_GIB:-35}"
LIVE_READY_TIMEOUT="${LIVE_READY_TIMEOUT:-60}"
REMOTE_DIR_NAME="perence-nemochonk-tp2"
REMOTE_MODEL0_REL="models/NemoChonk-Nano-95B-A7B-NVFP4"
# Round-6 replicated-all shard paths (preferred) and round-5 replicated paths (fallback).
ALL_MODEL1_REL="models/NemoChonk-Nano-95B-A7B-NVFP4-tp2-replicated-all"
ALL_RANK0_REL="$REMOTE_MODEL0_REL/tp2-replicated-all/rank0.ncbin"
ALL_RANK1_REL="$ALL_MODEL1_REL/rank1.ncbin"
ALL_RANK1_SRC_REL="$REMOTE_MODEL0_REL/tp2-replicated-all/rank1.ncbin"
REP_MODEL1_REL="models/NemoChonk-Nano-95B-A7B-NVFP4-tp2-replicated"
REP_RANK0_REL="$REMOTE_MODEL0_REL/tp2-replicated/rank0.ncbin"
REP_RANK1_REL="$REP_MODEL1_REL/rank1.ncbin"
REP_RANK1_SRC_REL="$REMOTE_MODEL0_REL/tp2-replicated/rank1.ncbin"
SHARD_SET="${TP2_SHARD_SET:-auto}"
case "$SHARD_SET" in auto|all|replicated) ;; *) echo "ERROR: TP2_SHARD_SET must be auto, all or replicated (got '$SHARD_SET')" >&2; exit 2 ;; esac
REMOTE_MODEL1_REL=""
REMOTE_RANK0_SHARD_REL=""
REMOTE_RANK1_SHARD_REL=""
REMOTE_RANK1_SRC_REL=""
LIVE_EXTRA_FLAGS="${LIVE_EXTRA_FLAGS:-}"
LIVE_RANK0_EXTRA_FLAGS="${LIVE_RANK0_EXTRA_FLAGS:-$LIVE_EXTRA_FLAGS}"
LIVE_RANK1_EXTRA_FLAGS="${LIVE_RANK1_EXTRA_FLAGS:-$LIVE_EXTRA_FLAGS}"
# Round-5 prefill-tuned allreduce chunk size (8 MiB max_bytes -> RDMA D3
# adaptive ring slots=1). Kept as default for the replicated live service;
# override with PERENCE_TP_AR_CHUNK_KIB if needed.
export PERENCE_TP_AR_CHUNK_KIB="${PERENCE_TP_AR_CHUNK_KIB:-8192}"

ssh0() { ssh -o ConnectTimeout=10 -o ServerAliveInterval=10 -o BatchMode=yes spark-1990 "$@"; }
ssh1() { ssh -o ConnectTimeout=10 -o ServerAliveInterval=10 -o BatchMode=yes -o HostName=100.104.112.120 spark-0799 "$@"; }

T_START=$(date +%s)
echo "== Perence TP2 live start $(date -u +%Y-%m-%dT%H:%M:%SZ) =="
echo "local source: $LOCAL_SRC"
echo "live port: $LIVE_PORT, served model: $LIVE_MODEL, tp port: $LIVE_TP_PORT (ctrl $LIVE_TP_CTRL_PORT)"

# ---------------------------------------------------------------------------
# 0. Stop existing live service (ours only) unless --no-stop / --build-only.
# ---------------------------------------------------------------------------
if [ "$BUILD_ONLY" -eq 0 ] && [ "$NO_STOP" -eq 0 ]; then
  "$SCRIPT_DIR/stop_tp2_live.sh" --quiet || true
fi

# ---------------------------------------------------------------------------
# 1. Memory and disk guard on both Sparks.
# ---------------------------------------------------------------------------
guard_host() {
  local name="$1" runner="$2"
  local out
  if ! out="$($runner "set -e; a=\$(awk '/MemAvailable/{print \$2}' /proc/meminfo); f=\$(df -Pk \"\$HOME\" | awk 'NR==2{print \$4}'); echo \"\$a \$f\"")"; then
    echo "ERROR: memory/disk guard ssh failed on $name" >&2; exit 1
  fi
  local a f
  a="$(echo "$out" | awk '{print $1}')"
  f="$(echo "$out" | awk '{print $2}')"
  local free_gib=$((f / 1024 / 1024))
  echo "  $name: MemAvailable=$((a / 1024)) MiB, disk free=${free_gib} GiB"
  if [ "$a" -lt "$MIN_MEM_KB" ]; then
    echo "ERROR: $name MemAvailable ${a} kB < ${MIN_MEM_KB} kB" >&2; exit 1
  fi
  if [ "$f" -lt $((MIN_FREE_GIB * 1024 * 1024)) ]; then
    echo "ERROR: $name free disk ${free_gib} GiB < ${MIN_FREE_GIB} GiB" >&2; exit 1
  fi
}
echo "[1/7] memory/disk guard"
guard_host spark-1990 ssh0
guard_host spark-0799 ssh1

# ---------------------------------------------------------------------------
# 2. Resolve remote homes and rsync source to both Sparks (exclude target/.git).
# ---------------------------------------------------------------------------
R0_HOME="$(ssh0 'echo "$HOME"')"
R1_HOME="$(ssh1 'echo "$HOME"')"
# Resolve shard set now that homes are known, before any copy/build/launch.
new_r0=0; new_r1_src=0; new_r1_dst=0
ssh0 "test -s \"\$HOME/$ALL_RANK0_REL\"" && new_r0=1 || true
ssh0 "test -s \"\$HOME/$ALL_RANK1_SRC_REL\"" && new_r1_src=1 || true
ssh1 "test -s \"\$HOME/$ALL_RANK1_REL\"" && new_r1_dst=1 || true
old_r0=0; old_r1_src=0; old_r1_dst=0
ssh0 "test -s \"\$HOME/$REP_RANK0_REL\"" && old_r0=1 || true
ssh0 "test -s \"\$HOME/$REP_RANK1_SRC_REL\"" && old_r1_src=1 || true
ssh1 "test -s \"\$HOME/$REP_RANK1_REL\"" && old_r1_dst=1 || true
SELECTED_SET=""
if [ "$SHARD_SET" = "all" ]; then
  if [ "$new_r0" -eq 1 ] && { [ "$new_r1_src" -eq 1 ] || [ "$new_r1_dst" -eq 1 ]; }; then SELECTED_SET="all"; else echo "ERROR: TP2_SHARD_SET=all but round-6 tp2-replicated-all shards are not ready (r0=$new_r0 r1_1990=$new_r1_src r1_0799=$new_r1_dst)" >&2; exit 1; fi
elif [ "$SHARD_SET" = "replicated" ]; then
  if [ "$old_r0" -eq 1 ] && { [ "$old_r1_src" -eq 1 ] || [ "$old_r1_dst" -eq 1 ]; }; then SELECTED_SET="replicated"; else echo "ERROR: TP2_SHARD_SET=replicated but round-5 tp2-replicated shards missing" >&2; exit 1; fi
else
  # auto: prefer new all shards; fallback to old only when no new set exists.
  if [ "$new_r0" -eq 1 ] && { [ "$new_r1_src" -eq 1 ] || [ "$new_r1_dst" -eq 1 ]; }; then
    SELECTED_SET="all"
  elif [ "$new_r0" -eq 1 ] || [ "$new_r1_src" -eq 1 ] || [ "$new_r1_dst" -eq 1 ]; then
    echo "ERROR: round-6 tp2-replicated-all shards are partially present (r0=$new_r0 r1_1990=$new_r1_src r1_0799=$new_r1_dst); refusing mismatched pair (set TP2_SHARD_SET=replicated to force fallback)" >&2; exit 1
  elif [ "$old_r0" -eq 1 ] && { [ "$old_r1_src" -eq 1 ] || [ "$old_r1_dst" -eq 1 ]; }; then
    SELECTED_SET="replicated"
    echo "  NOTE: round-6 tp2-replicated-all shards not ready; falling back to round-5 tp2-replicated shards"
  else
    echo "ERROR: no usable TP2 shard set found on Sparks (new all r0=$new_r0 r1=$new_r1_src/$new_r1_dst; old replicated r0=$old_r0 r1=$old_r1_src/$old_r1_dst)" >&2; exit 1
  fi
fi
if [ "$SELECTED_SET" = "all" ]; then
  REMOTE_MODEL1_REL="$ALL_MODEL1_REL"; REMOTE_RANK0_SHARD_REL="$ALL_RANK0_REL"; REMOTE_RANK1_SHARD_REL="$ALL_RANK1_REL"; REMOTE_RANK1_SRC_REL="$ALL_RANK1_SRC_REL"
  EXPECT_MD5_R0="${EXPECT_MD5_R0_ALL:-089140833ac497a3aa8908de54c5eea3}"; EXPECT_MD5_R1="${EXPECT_MD5_R1_ALL:-cc73f202f5ff3343cf7717d4ff42c491}"
  SHARD_SET_LABEL="tp2-replicated-all (round 6, shared+dense+gdp_wo+dsa_wo)"
else
  REMOTE_MODEL1_REL="$REP_MODEL1_REL"; REMOTE_RANK0_SHARD_REL="$REP_RANK0_REL"; REMOTE_RANK1_SHARD_REL="$REP_RANK1_REL"; REMOTE_RANK1_SRC_REL="$REP_RANK1_SRC_REL"
  EXPECT_MD5_R0="${EXPECT_MD5_R0:-b175194055e1005b8af6d375bf7e91e5}"; EXPECT_MD5_R1="${EXPECT_MD5_R1:-34b2c3a55fb3853eabda7a1526d5b039}"
  SHARD_SET_LABEL="tp2-replicated (round 5 fallback, shared+dense)"
fi
echo "shard set: $SHARD_SET_LABEL"
echo "  rank0 shard: spark-1990:~/$REMOTE_RANK0_SHARD_REL"
echo "  rank1 shard: spark-0799:~/$REMOTE_RANK1_SHARD_REL"
if [ "$NO_BUILD" -eq 0 ]; then
echo "[2/7] rsync $LOCAL_SRC -> spark-1990:$R0_HOME/$REMOTE_DIR_NAME and spark-0799:$R1_HOME/$REMOTE_DIR_NAME"
rsync -az --delete --exclude target --exclude .git -e "ssh -o ConnectTimeout=10 -o BatchMode=yes" \
  "$LOCAL_SRC/" "spark-1990:$R0_HOME/$REMOTE_DIR_NAME/" > "$LOCAL_STATE/rsync-1990.log" 2>&1 &
RS0=$!
rsync -az --delete --exclude target --exclude .git \
  -e "ssh -o ConnectTimeout=10 -o BatchMode=yes -o HostName=100.104.112.120" \
  "$LOCAL_SRC/" "spark-0799:$R1_HOME/$REMOTE_DIR_NAME/" > "$LOCAL_STATE/rsync-0799.log" 2>&1 &
RS1=$!
if ! wait "$RS0"; then echo "ERROR: rsync to spark-1990 failed:" >&2; cat "$LOCAL_STATE/rsync-1990.log" >&2; exit 1; fi
if ! wait "$RS1"; then echo "ERROR: rsync to spark-0799 failed:" >&2; cat "$LOCAL_STATE/rsync-0799.log" >&2; exit 1; fi
else
  echo "[2/7] --no-build: keeping existing remote source/binary on both Sparks"
fi

# ---------------------------------------------------------------------------
# 3. Verify shards exist (+ size/md5) in parallel with building.
# ---------------------------------------------------------------------------
echo "[3/7] verifying TP2 shards (size + md5) and building cubins + release binary on both Sparks (background)"
cat > "$LOCAL_STATE/check_shard.sh" <<'REMOTE'
set -euo pipefail
f="$1"
if [ ! -s "$f" ]; then echo "MISSING $f"; exit 1; fi
sz=$(stat -c %s "$f")
if [ "$sz" -lt 20000000000 ]; then echo "TOO_SMALL $f size=$sz"; exit 1; fi
echo "size=$sz path=$f"
if [ "${SKIP_MD5:-0}" = "1" ]; then echo "md5=skipped (SKIP_MD5=1)"; else echo "md5=$(md5sum "$f" | awk '{print $1}')"; fi
REMOTE
SKIP_MD5="${SKIP_MD5:-0}"
# Ensure selected rank1 shard exists on spark-0799; if missing, stream-copy
# it from spark-1990's matching directory (memory/disk guards already passed
# above; explicit free-disk check before copy; never overwrites the old ...
# shard dirs). Atomic temp+rename so a failed copy cannot leave a half-written
# shard in place. Tokenizer/metadata copied alongside if absent.
if ! ssh1 "test -s \"\$HOME/$REMOTE_RANK1_SHARD_REL\""; then
  echo "  rank1 shard missing on spark-0799; copying from spark-1990:~/$REMOTE_RANK1_SRC_REL"
  ssh0 "test -s \"\$HOME/$REMOTE_RANK1_SRC_REL\"" || { echo "ERROR: source rank1 shard missing on spark-1990: ~/$REMOTE_RANK1_SRC_REL" >&2; exit 1; }
  ssh1 "mkdir -p \"\$HOME/$REMOTE_MODEL1_REL\" && df -Pk \"\$HOME\" | awk 'NR==2{if (\$4 < 36700160) { print \"ERROR: insufficient disk for rank1 copy\"; exit 1 }}'"
  ssh0 "cat \"\$HOME/$REMOTE_RANK1_SRC_REL\"" | ssh1 "cat > \"\$HOME/$REMOTE_RANK1_SHARD_REL.tmp\" && mv -f \"\$HOME/$REMOTE_RANK1_SHARD_REL.tmp\" \"\$HOME/$REMOTE_RANK1_SHARD_REL\""
  for meta in params.json tekken.json; do
    if ! ssh1 "test -s \"\$HOME/$REMOTE_MODEL1_REL/$meta\""; then
      ssh0 "cat \"\$HOME/$REMOTE_MODEL0_REL/$meta\"" | ssh1 "cat > \"\$HOME/$REMOTE_MODEL1_REL/$meta\""
    fi
  done
fi
ssh0 "SKIP_MD5=$SKIP_MD5 bash -s" -- "\$HOME/$REMOTE_RANK0_SHARD_REL" < "$LOCAL_STATE/check_shard.sh" > "$LOCAL_STATE/shard-1990.log" 2>&1 &
SH0=$!
ssh1 "SKIP_MD5=$SKIP_MD5 bash -s" -- "\$HOME/$REMOTE_RANK1_SHARD_REL" < "$LOCAL_STATE/check_shard.sh" > "$LOCAL_STATE/shard-0799.log" 2>&1 &
SH1=$!

cat > "$LOCAL_STATE/remote_build.sh" <<'REMOTE'
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cd "$HOME/perence-nemochonk-tp2"
mkdir -p target "$HOME/tp2-live"
echo "[build] host=$(hostname) start=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "[build] TP1 cubin"
nvcc -O3 -arch=sm_121a --use_fast_math -DNC_TP=1 -cubin nemochonk-model/kernels/nemochonk_sm121a.cu -o target/nemochonk_sm121a.cubin
echo "[build] TP2 cubin"
nvcc -O3 -arch=sm_121a --use_fast_math -DNC_TP=2 -cubin nemochonk-model/kernels/nemochonk_sm121a.cu -o target/nemochonk_sm121a_tp2.cubin
echo "[build] RDMA collective cubin"
nvcc -O3 -arch=sm_121a --use_fast_math -cubin nemochonk-rdma/csrc/tp_allreduce_sm121a.cu -o target/tp_allreduce_sm121a.cubin
echo "[build] cargo build --release -p perence-nemochonk --features cuda,tp2"
cargo build --release -p perence-nemochonk --features cuda,tp2
echo "[build] cargo build --release -p nemochonk-rdma --bin tp_allreduce_bench"
cargo build --release -p nemochonk-rdma --bin tp_allreduce_bench
ls -l target/release/perence-nemochonk target/release/tp_allreduce_bench target/nemochonk_sm121a.cubin target/nemochonk_sm121a_tp2.cubin target/tp_allreduce_sm121a.cubin
echo "[build] OK host=$(hostname) done=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
REMOTE
if [ "$NO_BUILD" -eq 0 ]; then
ssh0 'bash -s' < "$LOCAL_STATE/remote_build.sh" > "$LOCAL_STATE/build-1990.log" 2>&1 &
B0=$!
ssh1 'bash -s' < "$LOCAL_STATE/remote_build.sh" > "$LOCAL_STATE/build-0799.log" 2>&1 &
B1=$!
else
  B0=""; B1=""
fi

if ! wait "$SH0"; then echo "ERROR: rank0.ncbin check failed on spark-1990:" >&2; cat "$LOCAL_STATE/shard-1990.log" >&2; exit 1; fi
if ! wait "$SH1"; then echo "ERROR: rank1.ncbin check failed on spark-0799:" >&2; cat "$LOCAL_STATE/shard-0799.log" >&2; exit 1; fi
SHARD0_INFO="$(tr '\n' ' ' < "$LOCAL_STATE/shard-1990.log")"
SHARD1_INFO="$(tr '\n' ' ' < "$LOCAL_STATE/shard-0799.log")"
echo "  spark-1990: $SHARD0_INFO"
echo "  spark-0799: $SHARD1_INFO"
MD5_R0="$(sed -n 's/^md5=//p' "$LOCAL_STATE/shard-1990.log" | head -1)"
MD5_R1="$(sed -n 's/^md5=//p' "$LOCAL_STATE/shard-0799.log" | head -1)"
if [ "$MD5_R0" != "skipped (SKIP_MD5=1)" ]; then
  if [ -n "$EXPECT_MD5_R0" ] && [ -n "$EXPECT_MD5_R1" ]; then
    if [ "$MD5_R0" != "$EXPECT_MD5_R0" ] || [ "$MD5_R1" != "$EXPECT_MD5_R1" ]; then
      echo "  WARNING: shard md5 differs from expected $SELECTED_SET hashes (rank0=$MD5_R0 expected $EXPECT_MD5_R0, rank1=$MD5_R1 expected $EXPECT_MD5_R1)"
      if [ "${EXPECT_STRICT_SHARDS:-0}" = "1" ]; then echo "ERROR: strict shard md5 check failed" >&2; exit 1; fi
    fi
  else
    echo "  NOTE: no hardcoded expected md5 for $SELECTED_SET; relying on 0799==1990 rank1 cross-check"
  fi
  # Cross-check 0799 rank1 equals 1990 matching rank1 source.
  MD5_R1_1990="$(ssh0 "md5sum \"\$HOME/$REMOTE_RANK1_SRC_REL\" | awk '{print \$1}'" 2>/dev/null || true)"
  if [ -n "$MD5_R1_1990" ] && [ "$MD5_R1" != "$MD5_R1_1990" ]; then
    echo "ERROR: spark-0799 rank1 md5 ($MD5_R1) != spark-1990 rank1 md5 ($MD5_R1_1990)" >&2
    exit 1
  fi
fi
if [ "$NO_BUILD" -eq 0 ]; then
  if ! wait "$B0"; then echo "ERROR: build failed on spark-1990 (log tail):" >&2; tail -n 80 "$LOCAL_STATE/build-1990.log" >&2; exit 1; fi
  if ! wait "$B1"; then echo "ERROR: build failed on spark-0799 (log tail):" >&2; tail -n 80 "$LOCAL_STATE/build-0799.log" >&2; exit 1; fi
  echo "  build OK on both Sparks ($(grep -m1 'Finished' "$LOCAL_STATE/build-1990.log" || true))"
  # Copy build logs to the remote live dir for later inspection.
  ssh0 "cat > \"\$HOME/tp2-live/build-1990.log\"" < "$LOCAL_STATE/build-1990.log" || true
  ssh1 "cat > \"\$HOME/tp2-live/build-0799.log\"" < "$LOCAL_STATE/build-0799.log" || true
else
  echo "  --no-build: verified existing remote binaries/cubins"
  ssh0 'test -x "$HOME/perence-nemochonk-tp2/target/release/perence-nemochonk" && echo "  spark-1990 binary: $(ls -l "$HOME/perence-nemochonk-tp2/target/release/perence-nemochonk")"; if [ -x "$HOME/perence-nemochonk-tp2/target/release/tp_allreduce_bench" ]; then echo "  spark-1990 tp_allreduce_bench: $(ls -l "$HOME/perence-nemochonk-tp2/target/release/tp_allreduce_bench")"; else echo "  WARNING: spark-1990 missing tp_allreduce_bench (run without --no-build)"; fi' || { echo "ERROR: missing binary on spark-1990" >&2; exit 1; }
  ssh1 'test -x "$HOME/perence-nemochonk-tp2/target/release/perence-nemochonk" && echo "  spark-0799 binary: $(ls -l "$HOME/perence-nemochonk-tp2/target/release/perence-nemochonk")"; if [ -x "$HOME/perence-nemochonk-tp2/target/release/tp_allreduce_bench" ]; then echo "  spark-0799 tp_allreduce_bench: $(ls -l "$HOME/perence-nemochonk-tp2/target/release/tp_allreduce_bench")"; else echo "  WARNING: spark-0799 missing tp_allreduce_bench (run without --no-build)"; fi' || { echo "ERROR: missing binary on spark-0799" >&2; exit 1; }
fi

if [ "$BUILD_ONLY" -eq 1 ]; then
  echo "BUILD_ONLY_OK elapsed=$(($(date +%s) - T_START))s"
  exit 0
fi

# ---------------------------------------------------------------------------
# 4. Environment passthrough to both ranks.
# ---------------------------------------------------------------------------
REMOTE_ENV=""
for v in PERENCE_TP_PROFILE PERENCE_TP_AR_CHUNK_KIB PERENCE_TP_REPLICATED_GROUPS \
         PERENCE_PREFIX_CHECKPOINT_CHUNKS PERENCE_MTP_MAX_DEPTH PERENCE_MTP_DEPTH PERENCE_NO_MTP_ADAPTIVE \
         PERENCE_TP_PROXY_CPU PERENCE_TP_READER_CPU PERENCE_TP_PROXY_SPIN_US PERENCE_TP_PROXY_SLEEP_US \
         PERENCE_TP_GID_INDEX PERENCE_TP_RAILS PERENCE_TP_RDMA_DEV PERENCE_TP_HANDSHAKE_TIMEOUT_SECS \
         PERENCE_TP_FUSED_AR PERENCE_GPU_CPU PERENCE_HTTP_CPUS PERENCE_CU_CTX_SCHED \
         PERENCE_WEIGHT_LOAD_MODE PERENCE_BOOT_PRELOAD_GIB PERENCE_DIRECT_IO_READERS \
         PERENCE_DIRECT_IO_CHUNK_MIB PERENCE_VMM_PREFETCH_CHUNK_MIB PERENCE_LARGE_ALLOC_MODE \
         PERENCE_WARM_MAX_TOKENS PERENCE_WARM_CHUNK_TOKENS RUST_LOG; do
  if [ "${!v+x}" = "x" ]; then
    REMOTE_ENV+="$v=$(printf '%q' "${!v}") "
  fi
done
echo "  remote env: ${REMOTE_ENV:-<none>}"

# ---------------------------------------------------------------------------
# 5. Start rank1 follower on spark-0799 (background, pid/log in ~/tp2-live).
# ---------------------------------------------------------------------------
echo "[4/7] starting rank1 follower on spark-0799"
R1_ARGS="--tp-size 2 --tp-rank 1 --tp-ip 10.10.2.2 --tp-peer 10.10.2.1 --tp-port $LIVE_TP_PORT --tp-rdma-dev auto --tp-cubin target/tp_allreduce_sm121a.cubin --tp-follower --ncbin \"\$HOME/$REMOTE_RANK1_SHARD_REL\" --cubin target/nemochonk_sm121a_tp2.cubin --tekken \"\$HOME/$REMOTE_MODEL1_REL/tekken.json\" --max-concurrent-slots $LIVE_MAX_SLOTS --max-prefill-chunk $LIVE_MAX_PREFILL_CHUNK $LIVE_RANK1_EXTRA_FLAGS"
ssh1 "bash -s" <<REMOTE
set -euo pipefail
cd "\$HOME/$REMOTE_DIR_NAME"
mkdir -p "\$HOME/tp2-live"
echo "[live] starting rank1 follower \$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "\$HOME/tp2-live/rank1.log"
nohup env $REMOTE_ENV ./target/release/perence-nemochonk $R1_ARGS >> "\$HOME/tp2-live/rank1.log" 2>&1 < /dev/null &
echo \$! > "\$HOME/tp2-live/rank1.pid"
cat "\$HOME/tp2-live/rank1.pid"
REMOTE
R1_PID="$(ssh1 'cat "$HOME/tp2-live/rank1.pid"' | tr -d '[:space:]')"
echo "  rank1 pid=$R1_PID; waiting for rank1 weights load (TP collective handshake point)"
set +e
# Rank1 loads weights then blocks in TpCollective::connect waiting for rank0 on the
# TP port; it only binds the mirror control port (tp_port+1) after rank0 joins the
# collective handshake. So wait for the "connecting TP collective" log line, then
# start rank0 which completes the handshake and connects the control channel.
R1_WAIT="$(ssh1 "pid=\$(cat \"\$HOME/tp2-live/rank1.pid\"); for i in \$(seq 1 160); do if ! kill -0 \"\$pid\" 2>/dev/null; then echo RANK1_DIED; exit 2; fi; if grep -q 'connecting TP collective' \"\$HOME/tp2-live/rank1.log\" 2>/dev/null; then echo RANK1_TP_READY; exit 0; fi; sleep 0.25; done; echo RANK1_TIMEOUT; exit 3" 2>&1)"
R1_RC=$?
set -e
if [ "$R1_RC" -ne 0 ]; then
  echo "ERROR: rank1 follower did not become ready ($R1_WAIT)" >&2
  echo "--- spark-0799 rank1.log tail ---" >&2
  ssh1 'tail -n 80 "$HOME/tp2-live/rank1.log"' >&2 || true
  "$SCRIPT_DIR/stop_tp2_live.sh" --quiet >/dev/null 2>&1 || true
  exit 1
fi

# ---------------------------------------------------------------------------
# 6. Start rank0 live server on spark-1990 (HTTP 0.0.0.0:18605).
# ---------------------------------------------------------------------------
echo "[5/7] starting rank0 live server on spark-1990 (0.0.0.0:$LIVE_PORT)"
R0_ARGS="--tp-size 2 --tp-rank 0 --tp-ip 10.10.2.1 --tp-peer 10.10.2.2 --tp-port $LIVE_TP_PORT --tp-rdma-dev auto --tp-cubin target/tp_allreduce_sm121a.cubin --ncbin \"\$HOME/$REMOTE_RANK0_SHARD_REL\" --cubin target/nemochonk_sm121a_tp2.cubin --tekken \"\$HOME/$REMOTE_MODEL0_REL/tekken.json\" --bind 0.0.0.0:$LIVE_PORT --served-model-name $LIVE_MODEL --max-concurrent-slots $LIVE_MAX_SLOTS --max-prefill-chunk $LIVE_MAX_PREFILL_CHUNK $LIVE_RANK0_EXTRA_FLAGS"
T_RANK0=$(date +%s)
ssh0 "bash -s" <<REMOTE
set -euo pipefail
cd "\$HOME/$REMOTE_DIR_NAME"
mkdir -p "\$HOME/tp2-live"
echo "[live] starting rank0 leader \$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "\$HOME/tp2-live/rank0.log"
nohup env $REMOTE_ENV ./target/release/perence-nemochonk $R0_ARGS >> "\$HOME/tp2-live/rank0.log" 2>&1 < /dev/null &
echo \$! > "\$HOME/tp2-live/rank0.pid"
cat "\$HOME/tp2-live/rank0.pid"
REMOTE
R0_PID="$(ssh0 'cat "$HOME/tp2-live/rank0.pid"' | tr -d '[:space:]')"
echo "  rank0 pid=$R0_PID"

# ---------------------------------------------------------------------------
# 7. Open local SSH tunnel and wait for /health via tunnel (~60s timeout).
# ---------------------------------------------------------------------------
echo "[6/7] opening local SSH tunnel 127.0.0.1:$LIVE_PORT -> spark-1990:127.0.0.1:$LIVE_PORT"
EXISTING="$(lsof -nP -iTCP:"$LIVE_PORT" -sTCP:LISTEN 2>/dev/null | awk 'NR>1{print $1" pid="$2}' || true)"
if [ -n "$EXISTING" ]; then
  echo "ERROR: local port $LIVE_PORT already in use by another process: $EXISTING" >&2
  exit 1
fi
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o BatchMode=yes \
  -L "$LIVE_PORT:127.0.0.1:$LIVE_PORT" spark-1990 </dev/null > "$LOCAL_STATE/tunnel.log" 2>&1 &
TUNNEL_PID=$!
echo "$TUNNEL_PID" > "$LOCAL_STATE/tunnel.pid"

fail_live() {
  local msg="$1"
  echo "ERROR: $msg" >&2
  echo "--- spark-1990 rank0.log tail ---" >&2
  ssh0 'tail -n 80 "$HOME/tp2-live/rank0.log"' >&2 || true
  echo "--- spark-0799 rank1.log tail ---" >&2
  ssh1 'tail -n 80 "$HOME/tp2-live/rank1.log"' >&2 || true
  echo "--- local tunnel.log tail ---" >&2
  tail -n 20 "$LOCAL_STATE/tunnel.log" >&2 || true
  "$SCRIPT_DIR/stop_tp2_live.sh" --quiet >/dev/null 2>&1 || true
  exit 1
}

echo "[7/7] waiting for http://127.0.0.1:$LIVE_PORT/health (timeout ${LIVE_READY_TIMEOUT}s)"
READY=0
HEALTH=""
ITER=0
while :; do
  NOW=$(date +%s)
  ELAPSED=$((NOW - T_RANK0))
  if [ "$ELAPSED" -ge "$LIVE_READY_TIMEOUT" ]; then break; fi
  if ! kill -0 "$TUNNEL_PID" 2>/dev/null; then fail_live "SSH tunnel exited early (port forward failed)"; fi
  HEALTH="$(curl -sS -m 1 "http://127.0.0.1:$LIVE_PORT/health" 2>/dev/null || true)"
  if echo "$HEALTH" | grep -Eq '"status"[[:space:]]*:[[:space:]]*"ok"'; then READY=1; break; fi
  ITER=$((ITER + 1))
  if [ $((ITER % 10)) -eq 0 ]; then
    if ! ssh0 'kill -0 "$(cat "$HOME/tp2-live/rank0.pid")" 2>/dev/null'; then fail_live "rank0 process exited before becoming healthy"; fi
  fi
  sleep 0.25
done
if [ "$READY" -ne 1 ]; then fail_live "not healthy within ${LIVE_READY_TIMEOUT}s (last health: ${HEALTH:-<none>})"; fi
T_READY=$(date +%s)
READY_AFTER_RANK0=$((T_READY - T_RANK0))
READY_TOTAL=$((T_READY - T_START))

MODELS="$(curl -sS -m 5 "http://127.0.0.1:$LIVE_PORT/v1/models" 2>/dev/null || true)"
# Extract engine boot timings from both rank logs (weights_load_s/cubin_load_s/ready_s).
extract_boot() {
  local runner="$1" logpath="$2" field="$3"
  "$runner" "sed 's/\\x1b\\[[0-9;]*m//g' \"\$HOME/$logpath\" | grep 'NemoChonk GB10 sm_121a engine ready' | tail -1 | sed -n 's/.*${field}: \\([0-9.]*\\).*/\\1/p'" 2>/dev/null || true
}
R0_WEIGHTS_S="$(extract_boot ssh0 tp2-live/rank0.log weights_load_s)"
R0_CUBIN_S="$(extract_boot ssh0 tp2-live/rank0.log cubin_load_s)"
R0_ENGINE_READY_S="$(extract_boot ssh0 tp2-live/rank0.log ready_s)"
R1_WEIGHTS_S="$(extract_boot ssh1 tp2-live/rank1.log weights_load_s)"
R1_CUBIN_S="$(extract_boot ssh1 tp2-live/rank1.log cubin_load_s)"
R1_ENGINE_READY_S="$(extract_boot ssh1 tp2-live/rank1.log ready_s)"
echo "HEALTH: $HEALTH"
echo "MODELS: $MODELS"
echo "BOOT_TIMINGS rank0_weights_load_s=${R0_WEIGHTS_S:-?} rank0_cubin_load_s=${R0_CUBIN_S:-?} rank0_engine_ready_s=${R0_ENGINE_READY_S:-?} rank1_weights_load_s=${R1_WEIGHTS_S:-?} rank1_cubin_load_s=${R1_CUBIN_S:-?} rank1_engine_ready_s=${R1_ENGINE_READY_S:-?}"
echo "LIVE_READY ready_after_rank0_s=$READY_AFTER_RANK0 ready_total_s=$READY_TOTAL url=http://127.0.0.1:$LIVE_PORT/v1 model=$LIVE_MODEL rank0_pid=$R0_PID rank1_pid=$R1_PID tunnel_pid=$TUNNEL_PID"
echo "logs: spark-1990:~/tp2-live/rank0.log spark-0799:~/tp2-live/rank1.log local:$LOCAL_STATE/tunnel.log"
echo "shards: set=$SELECTED_SET rank0=$MD5_R0 rank1=$MD5_R1 rank0_path=~/$REMOTE_RANK0_SHARD_REL rank1_path=~/$REMOTE_RANK1_SHARD_REL"
echo "env: PERENCE_TP_AR_CHUNK_KIB=$PERENCE_TP_AR_CHUNK_KIB"
cat > "$LOCAL_STATE/live.env" <<EOF
LIVE_URL=http://127.0.0.1:$LIVE_PORT/v1
LIVE_MODEL=$LIVE_MODEL
RANK0_PID=$R0_PID
RANK1_PID=$R1_PID
TUNNEL_PID=$TUNNEL_PID
READY_AFTER_RANK0_S=$READY_AFTER_RANK0
READY_TOTAL_S=$READY_TOTAL
BOOT_READY_S_R0=${R0_ENGINE_READY_S:-}
BOOT_WEIGHTS_LOAD_S_R0=${R0_WEIGHTS_S:-}
BOOT_CUBIN_LOAD_S_R0=${R0_CUBIN_S:-}
BOOT_READY_S_R1=${R1_ENGINE_READY_S:-}
BOOT_WEIGHTS_LOAD_S_R1=${R1_WEIGHTS_S:-}
BOOT_CUBIN_LOAD_S_R1=${R1_CUBIN_S:-}
SHARD_SET=$SELECTED_SET
SHARD_MD5_R0=$MD5_R0
SHARD_MD5_R1=$MD5_R1
TP_AR_CHUNK_KIB=$PERENCE_TP_AR_CHUNK_KIB
SHARD_RANK0_PATH=~/$REMOTE_RANK0_SHARD_REL
SHARD_RANK1_PATH=~/$REMOTE_RANK1_SHARD_REL
EOF
