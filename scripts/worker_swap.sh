#!/usr/bin/env bash
# Share the DeepSeek slot of the Spark with Inkling 2 Mini. The two models do not fit in the memory together.
#   worker_swap.sh status     show which servers are up; changes nothing
#   worker_swap.sh inkling    stop DeepSeek when it is idle, then serve Inkling 2 Mini on port 8000
#   worker_swap.sh deepseek   stop Inkling, then bring DeepSeek (8888) and Qwen (8889) back
#   worker_swap.sh ensure     the 23:00 timer (deploy/worker-restore.timer): the same as `deepseek`, but it does
#                             nothing when DeepSeek and Qwen are up and no Inkling container exists. When only
#                             Qwen is down (a failed restore, or a stop of the memory watch), it starts only Qwen
# `inkling` and `deepseek` start themselves in the tmux session `worker-swap` under `job run`, so a lost SSH
# connection does not stop a swap. They show the log until the swap ends. The log is logs/worker-swap.log.
#
# CAUTION: while Inkling serves, the stock bot, the night jobs and the deepseek-reasoner agent have no model.
# `inkling` refuses to start in the hours of the scheduled DeepSeek jobs (quiet_now); FORCE=1 turns that off.
#
# The restore order is fixed: stop Inkling, stop Qwen, start DeepSeek, start Qwen. A DeepSeek start beside Qwen
# failed on 2026-11-29 (the start check saw 89.04 GiB and needs 90.05 GiB), and a start that worked left 2.3 GiB,
# so the memory watch stopped Qwen later. Qwen is down for 5 to 9 minutes. A server gets up to IDLE_WAIT seconds to
# become idle before its stop; `inkling` then stops nothing, and the restore goes on, because the night jobs need
# DeepSeek. After the restore, one request tests each server. A failed restore sends ALERT_TO a message.
# Before each server start, tools/drop_page_cache.py drops the model weights in CACHE_DIRS from the page cache.
# A full page cache made the Qwen start after a DeepSeek start fail with "CUDA error: out of memory" (2026-12-02).
#
# Environment: SEQS (Inkling sequences, default 4), FORCE, LOG, ALERT_TO (default discord:#general), IDLE_WAIT,
# CACHE_DIRS (the folders of the page-cache drop, separated by spaces).
# A file results/worker-restore.hold that is less than 24 hours old makes `ensure` do nothing (a test window).
# SWAP_STUB names a file that replaces the server functions (tests/test_worker_swap.py).
set -u
S=${S:-/home/colin-spark/Projects/dsv4-specialize}
LOG=${LOG:-$S/logs/worker-swap.log}
PIDFILE=${PIDFILE:-$S/results/pair-qwen.pid}
HOLD=${HOLD:-$S/results/worker-restore.hold}
DS_CONTAINER=${DS_CONTAINER:-deepseek-v4-flash-code226t5-deepseek-v4-flash-1}
QWEN_START=${QWEN_START:-python3 -I /home/colin-spark/Projects/night-dream/spikes/qwen_lora_test.py --restore-only}
IMAGE=vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e
IMODEL=thinkingmachines/Inkling-2-Mini
INK=${INK:-inkling-worker}
SERVED=${SERVED:-inkling-2-mini}
SEQS=${SEQS:-4}
FORCE=${FORCE:-0}
ALERT_TO=${ALERT_TO:-discord:#general}
IDLE_WAIT=${IDLE_WAIT:-600}
DS_WAIT=${DS_WAIT:-1500}
INK_WAIT=${INK_WAIT:-1200}
TICK=${TICK:-5}
DROP_PY=${DROP_PY:-$(dirname "$(readlink -f "$0")")/../tools/drop_page_cache.py}
CACHE_DIRS=${CACHE_DIRS:-$HOME/.cache/huggingface/hub /home/colin-spark/Projects/DeepSeek-v4-Flash-One-DGX-Spark/data $S/data}
ACTION=${1:-status}

log() { echo "$(date '+%F %T') $*"; }
phase() { [ -n "${MACHINE_DASH_JOB:-}" ] && job set --phase "$1" > /dev/null 2>&1; log "phase: $1"; }
avail() { awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo; }
healthy() { curl -fsS --max-time 5 "http://127.0.0.1:$1/health" > /dev/null 2>&1; }
busy() { curl -s --max-time 5 "http://127.0.0.1:$1/metrics" | awk '/^vllm:num_requests_(running|waiting)\{/ {s += $2} END {print s + 0}'; }
port_free() { ! ss -ltn | grep -qE ":$1\b"; }
ds_state() { docker inspect -f '{{.State.Status}}' "$DS_CONTAINER" 2> /dev/null; }
ds_stop() { docker stop "$DS_CONTAINER" > /dev/null 2>&1; }
ds_start() { docker start "$DS_CONTAINER" > /dev/null; }
ink_state() { docker inspect -f '{{.State.Status}}' "$INK" 2> /dev/null; }
ink_rm() { docker logs "$INK" > "${LOG%.log}-inkling-server.log" 2>&1; docker rm -f "$INK" > /dev/null 2>&1; }
alert() { hermes send -q -t "$ALERT_TO" -s "worker-swap on the Spark" "$1" || log "the alert was not sent"; }
drop_cache() {  # a full page cache can make a CUDA allocation fail with 20+ GiB "available": drop the weights from it
  # shellcheck disable=SC2086
  log "$(python3 -I "$DROP_PY" $CACHE_DIRS 2>&1 | tail -1)"
}
qwen_pid() {  # the recorded Qwen pid, if that process is the Qwen server on port 8889
  local p c
  p=$(cat "$PIDFILE" 2> /dev/null) && [ -n "$p" ] && c=$(tr '\0' ' ' < "/proc/$p/cmdline" 2> /dev/null) || return 1
  case "$c" in *" serve "*"--port 8889 "*) echo "$p" ;; *) return 1 ;; esac
}
qwen_stop() {
  local p i
  p=$(qwen_pid) || return 0
  kill -TERM -- -"$p" 2> /dev/null || kill -TERM "$p"
  for i in $(seq 1 90); do [ -d "/proc/$p" ] || return 0; sleep 1; done
  kill -KILL -- -"$p" 2> /dev/null || kill -KILL "$p"
  sleep 5
}
qwen_start() { $QWEN_START 9>&-; }  # the Qwen server must not hold the lock of this script
smoke() {  # one short chat request to the server on port $1 gives HTTP 200
  local m
  m=$(curl -s --max-time 10 "http://127.0.0.1:$1/v1/models" | grep -oE '"id": ?"[^"]+"' | head -1 | cut -d'"' -f4)
  [ "$(curl -s --max-time 300 -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
    -d '{"model":"'"$m"'","max_tokens":8,"messages":[{"role":"user","content":"Say OK."}]}' \
    "http://127.0.0.1:$1/v1/chat/completions")" = 200 ]
}
ink_run() {  # $1: "draft" or "nodraft"
  local spec=()
  [ "$1" = draft ] && spec=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}')
  docker run -d --name "$INK" --gpus all --ipc=host --network host -e HF_HUB_OFFLINE=1 \
    -v "$HOME/.cache/huggingface:/root/.cache/huggingface" -v "$HOME/.cache/inkling-docker/vllm:/root/.cache/vllm" \
    -v "$HOME/.cache/inkling-docker/triton:/root/.triton" \
    "$IMAGE" "$IMODEL" --served-model-name "$SERVED" --host 127.0.0.1 --port 8000 --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.60 --kv-cache-memory-bytes 20G --max-model-len 262144 --max-num-seqs "$SEQS" \
    --max-num-batched-tokens 8192 --moe-backend humming --kv-cache-dtype fp8_e4m3 --limit-mm-per-prompt '{"image": 0}' \
    --enable-prefix-caching --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":['"$(seq -s, 1 "$SEQS")"'],"prefill_cudagraph_capture_token_sizes":[]}' \
    "${spec[@]}" --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice \
    --enable-per-request-metrics --generation-config auto > /dev/null
}
quiet_now() {  # 0 in the hours of the scheduled DeepSeek jobs; NOW replaces the clock (the tests)
  local d t
  read -r d t <<< "$(date ${NOW:+-d "$NOW"} '+%u %H%M')"
  t=$((10#$t))
  [ $t -ge 2230 ] || [ $t -lt 200 ] && return 0                    # the night jobs (00:30, 00:40, Sunday 01:00)
  [ "$d" -le 5 ] && [ $t -ge 430 ] && [ $t -lt 1000 ] && return 0  # the bot: Mon to Fri 05:00 to 09:40
  [ "$d" = 7 ] && [ $t -ge 830 ] && [ $t -lt 1000 ] && return 0    # the bot: the week ahead, Sunday 09:00
  return 1
}

wait_until() {  # wait_until SECONDS COMMAND...: 0 when the command gives 0 in time
  local end=$(($(date +%s) + $1))
  shift
  until "$@"; do [ "$(date +%s)" -ge "$end" ] && return 1; sleep "$TICK"; done
}
idle() { [ "$(busy "$1")" = 0 ] && sleep "$TICK" && [ "$(busy "$1")" = 0 ]; }
ds_up() {  # start DeepSeek and wait for its health; 1 when the container stops or the time ends
  ds_start
  wait_until "$DS_WAIT" eval 'healthy 8888 || case "$(ds_state)" in running | restarting) false ;; *) true ;; esac'
  healthy 8888 || { log "DeepSeek did not start: $(docker logs --tail 400 "$DS_CONTAINER" 2>&1 | grep -E 'ValueError|CUDA' | tail -1 | cut -c1-300)"; return 1; }
}
to_deepseek() {  # 0: DeepSeek and Qwen are up and each answered one request
  if [ -n "$(ink_state)" ]; then
    phase "stop Inkling"
    healthy 8000 && { wait_until "$IDLE_WAIT" idle 8000 || log "Inkling stayed busy for $IDLE_WAIT s: stop it anyway"; }
    ink_rm
  fi
  if ! healthy 8888; then
    phase "stop Qwen"
    healthy 8889 && { wait_until "$IDLE_WAIT" idle 8889 || log "Qwen stayed busy for $IDLE_WAIT s: stop it anyway"; }
    qwen_stop
    phase "start DeepSeek"
    ds_stop
    wait_until 120 eval '[ "$(avail)" -ge 100 ]' || log "only $(avail) GiB available before the DeepSeek start"
    drop_cache
    ds_up || { log "second try"; ds_stop; ds_up; }
  fi
  if ! healthy 8889; then
    phase "start Qwen"
    drop_cache  # the DeepSeek start read about 80 GiB of weights into the page cache (the failure of 2026-12-02)
    qwen_start || log "the Qwen start command failed"
  fi
  local ok=1 p
  for p in 8888 8889; do smoke $p || { ok=0; log "port $p gave no answer to the test request"; }; done
  log "RESTORE $([ $ok = 1 ] && echo DONE || echo FAIL): DeepSeek $(healthy 8888 && echo up || echo DOWN), Qwen $(healthy 8889 && echo up || echo DOWN), $(avail) GiB available"
  [ $ok = 1 ] || alert "The restore of the workers failed: DeepSeek $(healthy 8888 && echo up || echo DOWN), Qwen $(healthy 8889 && echo up || echo DOWN). Log: $LOG"
  [ $ok = 1 ]
}
ink_boot() {  # $1: "draft" or "nodraft"; 0 healthy and two tool-call turns gave HTTP 200
  local i code body
  docker rm -f "$INK" > /dev/null 2>&1
  ink_run "$1" || return 1
  wait_until "$INK_WAIT" eval 'healthy 8000 || [ "$(ink_state)" != running ]'
  body='{"model":"'$SERVED'","max_tokens":2000,"reasoning_effort":"medium","messages":[{"role":"user","content":"Read the file /work/a.txt with the tool."}],"tools":[{"type":"function","function":{"name":"read_file","description":"Read a file","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]}'
  for i in 1 2; do
    code=$(healthy 8000 && curl -s --max-time 300 -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' -d "$body" http://127.0.0.1:8000/v1/chat/completions)
    [ "$code" = 200 ] || { log "Inkling ($1) failed: turn $i gave HTTP ${code:-none}"; ink_rm; return 1; }
  done
}
to_inkling() {
  [ "$(ink_state)" = running ] && healthy 8000 && { log "Inkling serves already"; return 0; }
  [ "$FORCE" != 1 ] && quiet_now && { log "REFUSED: a scheduled job needs DeepSeek at this time (FORCE=1 turns this off); nothing stopped"; return 2; }
  [ -z "$(ink_state)" ] && ! port_free 8000 && { log "REFUSED: port 8000 is in use; nothing stopped"; return 2; }
  phase "wait for an idle DeepSeek"
  if healthy 8888; then
    wait_until "$IDLE_WAIT" idle 8888 || { log "REFUSED: DeepSeek stayed busy for $IDLE_WAIT s; nothing stopped"; return 2; }
  fi
  phase "stop DeepSeek"
  ds_stop
  wait_until 120 eval '[ "$(avail)" -ge 80 ]' || log "only $(avail) GiB available after the DeepSeek stop"
  phase "start Inkling"
  if ink_boot draft || ink_boot nodraft; then
    log "INKLING READY: model $SERVED at http://127.0.0.1:8000/v1, $SEQS sequences, $(avail) GiB available. Restore: worker_swap.sh deepseek"
    return 0
  fi
  log "Inkling did not start: restore DeepSeek"
  to_deepseek
  return 1
}
status() {
  echo "DeepSeek (8888): $(healthy 8888 && echo up || echo down), container $(ds_state)"
  echo "Qwen (8889):     $(healthy 8889 && echo up || echo down)"
  echo "Inkling (8000):  $(healthy 8000 && [ -n "$(ink_state)" ] && echo up || echo down), container $(ink_state || true)"
  echo "Available: $(avail) GiB. Scheduled DeepSeek job hours now: $(quiet_now && echo yes || echo no)"
}

# shellcheck disable=SC1090
[ -n "${SWAP_STUB:-}" ] && source "$SWAP_STUB"
case "$ACTION" in
  status) status; exit 0 ;;
  inkling | deepseek | ensure) ;;
  *) echo "usage: worker_swap.sh status|inkling|deepseek|ensure" >&2; exit 64 ;;
esac
mkdir -p "$(dirname "$LOG")"
if [ "$ACTION" != ensure ] && [ -z "${SWAP_DIRECT:-}" ]; then  # run in tmux under `job run`, and show the log
  tmux has-session -t worker-swap 2> /dev/null && { echo "A swap is in progress: tmux attach -t worker-swap" >&2; exit 3; }
  tmux new -d -s worker-swap job run --log "$LOG" --desc "worker-swap $ACTION: share the DeepSeek slot with Inkling 2 Mini (dsv4-specialize)" \
    "worker-swap-$ACTION" -- env SWAP_DIRECT=1 FORCE="$FORCE" SEQS="$SEQS" LOG="$LOG" bash "$(readlink -f "$0")" "$ACTION" || exit 1
  tail -n 0 -F "$LOG" 2> /dev/null &
  while tmux has-session -t worker-swap 2> /dev/null; do sleep 2; done
  kill $! 2> /dev/null
  exit "$(tail -n 3 "$LOG" | grep -oE "end: $ACTION, exit [0-9]+" | tail -n 1 | grep -oE "[0-9]+$" || echo 1)"
fi
exec >> "$LOG" 2>&1
exec 9> "$S/results/worker-swap.lock"
flock -w 1800 9 || { log "$ACTION: another swap held the lock for 30 minutes: stop"; exit 3; }
log "start: $ACTION (FORCE=$FORCE)"
case "$ACTION" in
  inkling) to_inkling ;;
  deepseek) to_deepseek ;;
  ensure)
    if [ -n "$(find "$HOLD" -mmin -1440 2> /dev/null)" ]; then log "ensure: the hold file $HOLD exists: nothing done"
    elif healthy 8888 && healthy 8889 && [ -z "$(ink_state)" ]; then log "ensure: DeepSeek and Qwen are up and no Inkling container exists: nothing done"
    else to_deepseek; fi ;;  # with DeepSeek up, this starts only Qwen
esac
rc=$?
log "end: $ACTION, exit $rc"
exit $rc
