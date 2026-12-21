#!/usr/bin/env bash
# Stop the Perence TP2 live service (rank0 on spark-1990, rank1 follower on
# spark-0799) and the local SSH tunnel. Only manages processes recorded in our
# pid files (or the live port 18605 listener on spark-1990); never touches
# other workers' scratch processes.
set -euo pipefail

LOCAL_STATE="${TP2_LIVE_LOCAL_STATE:-/tmp/perence-tp2-live}"
QUIET=0
if [ "${1:-}" = "--quiet" ]; then QUIET=1; fi

log() { if [ "$QUIET" -eq 0 ]; then echo "$@"; fi; }
warn() { echo "$@" >&2; }

ssh0() { ssh -o ConnectTimeout=10 -o ServerAliveInterval=10 -o BatchMode=yes spark-1990 "$@"; }
ssh1() { ssh -o ConnectTimeout=10 -o ServerAliveInterval=10 -o BatchMode=yes -o HostName=100.104.112.120 spark-0799 "$@"; }

# ---------------------------------------------------------------------------
# 1. Remote rank0 (spark-1990): graceful SIGTERM then SIGKILL.
# ---------------------------------------------------------------------------
rank0_pid=""
if ssh0 'test -f "$HOME/tp2-live/rank0.pid"' 2>/dev/null; then
  rank0_pid="$(ssh0 'cat "$HOME/tp2-live/rank0.pid"' 2>/dev/null | tr -d '[:space:]' || true)"
fi
if [ -n "$rank0_pid" ]; then
  log "stopping rank0 on spark-1990 (pid $rank0_pid)"
  ssh0 "pid='$rank0_pid'; if kill -0 \"\$pid\" 2>/dev/null; then cmd=\$(ps -p \"\$pid\" -o args= 2>/dev/null || true); case \"\$cmd\" in *perence-nemochonk*) kill -TERM \"\$pid\" 2>/dev/null || true; for i in \$(seq 1 40); do kill -0 \"\$pid\" 2>/dev/null || break; sleep 0.5; done; if kill -0 \"\$pid\" 2>/dev/null; then echo 'rank0 did not exit on SIGTERM, sending SIGKILL'; kill -KILL \"\$pid\" 2>/dev/null || true; fi;; *) echo \"pid \$pid is not perence-nemochonk (skipping): \$cmd\";; esac; fi; rm -f \"\$HOME/tp2-live/rank0.pid\"" || true
else
  log "no rank0 pid file on spark-1990"
fi
# Fallback: any listener still bound to our live port 18605 on spark-1990.
ssh0 "pids=\$(pgrep -f '[p]erence-nemochonk.*--bind 0\.0\.0\.0:18605' || true); if [ -n \"\$pids\" ]; then echo \"killing live-port rank0 leftovers:\$pids\"; kill -TERM \$pids 2>/dev/null || true; for i in \$(seq 1 20); do [ -z \"\$(pgrep -f '[p]erence-nemochonk.*--bind 0\.0\.0\.0:18605' || true)\" ] && break; sleep 0.5; done; kill -KILL \$(pgrep -f '[p]erence-nemochonk.*--bind 0\.0\.0\.0:18605' || true) 2>/dev/null || true; fi" || true

# ---------------------------------------------------------------------------
# 2. Remote rank1 follower (spark-0799): should exit on control EOF after
#    rank0 stops; otherwise SIGTERM/SIGKILL our recorded pid.
# ---------------------------------------------------------------------------
rank1_pid=""
if ssh1 'test -f "$HOME/tp2-live/rank1.pid"' 2>/dev/null; then
  rank1_pid="$(ssh1 'cat "$HOME/tp2-live/rank1.pid"' 2>/dev/null | tr -d '[:space:]' || true)"
fi
if [ -n "$rank1_pid" ]; then
  log "waiting for rank1 follower on spark-0799 (pid $rank1_pid) to exit on EOF"
  ssh1 "pid='$rank1_pid'; if kill -0 \"\$pid\" 2>/dev/null; then for i in \$(seq 1 20); do kill -0 \"\$pid\" 2>/dev/null || break; sleep 0.5; done; fi; if kill -0 \"\$pid\" 2>/dev/null; then cmd=\$(ps -p \"\$pid\" -o args= 2>/dev/null || true); case \"\$cmd\" in *perence-nemochonk*) echo 'rank1 still alive, sending SIGTERM'; kill -TERM \"\$pid\" 2>/dev/null || true; for i in \$(seq 1 20); do kill -0 \"\$pid\" 2>/dev/null || break; sleep 0.5; done; if kill -0 \"\$pid\" 2>/dev/null; then echo 'rank1 still alive, sending SIGKILL'; kill -KILL \"\$pid\" 2>/dev/null || true; fi;; *) echo \"pid \$pid is not perence-nemochonk (skipping): \$cmd\";; esac; fi; rm -f \"\$HOME/tp2-live/rank1.pid\"" || true
else
  log "no rank1 pid file on spark-0799"
fi

# ---------------------------------------------------------------------------
# 3. Local SSH tunnel (only our pid file, verified to be the 18605 forward).
# ---------------------------------------------------------------------------
if [ -f "$LOCAL_STATE/tunnel.pid" ]; then
  tpid="$(tr -d '[:space:]' < "$LOCAL_STATE/tunnel.pid" 2>/dev/null || true)"
  if [ -n "$tpid" ] && kill -0 "$tpid" 2>/dev/null; then
    tcmd="$(ps -p "$tpid" -o command= 2>/dev/null || true)"
    case "$tcmd" in
      *ssh*18605:127.0.0.1:18605*)
        log "stopping local SSH tunnel (pid $tpid)"
        kill -TERM "$tpid" 2>/dev/null || true
        for _ in $(seq 1 20); do kill -0 "$tpid" 2>/dev/null || break; sleep 0.1; done
        kill -KILL "$tpid" 2>/dev/null || true
        ;;
      *)
        warn "tunnel pid $tpid does not look like our SSH tunnel (skipping): $tcmd"
        ;;
    esac
  else
    log "local tunnel pid not running"
  fi
  rm -f "$LOCAL_STATE/tunnel.pid"
else
  log "no local tunnel pid file"
fi

# ---------------------------------------------------------------------------
# 4. Verification (report only; do not touch other workers' scratch jobs).
# ---------------------------------------------------------------------------
sleep 0.3
log "remaining perence-nemochonk processes:"
rem0="$(ssh0 "pgrep -af '[p]erence-nemochonk' || true" 2>/dev/null || true)"
rem1="$(ssh1 "pgrep -af '[p]erence-nemochonk' || true" 2>/dev/null || true)"
if [ -n "$rem0" ]; then log "  spark-1990 (not ours / other workers): $rem0"; else log "  spark-1990: none"; fi
if [ -n "$rem1" ]; then log "  spark-0799 (not ours / other workers): $rem1"; else log "  spark-0799: none"; fi
ours0="$(ssh0 "pgrep -f '[p]erence-nemochonk.*--bind 0\.0\.0\.0:18605' || true" 2>/dev/null || true)"
if [ -n "$ours0" ]; then warn "WARNING: live-port rank0 still running: $ours0"; exit 1; fi
if [ -n "$rank1_pid" ] && ssh1 "kill -0 '$rank1_pid' 2>/dev/null" 2>/dev/null; then
  warn "WARNING: our rank1 pid $rank1_pid still running"
  exit 1
fi
if [ -f "$LOCAL_STATE/tunnel.pid" ]; then
  warn "WARNING: tunnel pid file still present"
  exit 1
fi
log "TP2 live service stopped cleanly."
