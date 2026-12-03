"""Dry runs of worker_swap.sh (the DeepSeek slot shared with Inkling 2 Mini) with stub servers.
No docker, no change to a live server, no alert."""

import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent   # the repo root

# The state of the stub machine is one file per server in $STUB_DIR: "up" or "down" (the Inkling file: also "none").
STUB = r'''
st() { cat $STUB_DIR/$1; }
call() { echo "$*" >> $STUB_DIR/calls; }
healthy() { case $1 in 8888) [ "$(st ds)" = up ];; 8889) [ "$(st qwen)" = up ];; 8000) [ "$(st ink)" = up ];; esac; }
busy() { cat $STUB_DIR/busy; }
avail() { echo 110; }
port_free() { true; }
ds_state() { [ "$(st ds)" = up ] && echo running || echo exited; }
ds_stop() { call ds_stop; echo down > $STUB_DIR/ds; }
ds_start() {  # the outcomes of the DeepSeek starts are in $STUB_DIR/boots, one per start
  call ds_start; N=$((${N:-0} + 1))
  [ "$(sed -n "${N}p" $STUB_DIR/boots)" = ok ] && echo up > $STUB_DIR/ds
}
ink_state() { case "$(st ink)" in up) echo running;; down) echo exited;; esac; }
ink_rm() { call ink_rm; echo none > $STUB_DIR/ink; }
ink_run() { call "ink_run $1"; [ "$(cat $STUB_DIR/ink_boot)" = "$1" ] && echo up > $STUB_DIR/ink; }
ink_boot() { ink_run "$1"; healthy 8000; }
drop_cache() { call drop_cache; }
qwen_stop() { call qwen_stop; echo down > $STUB_DIR/qwen; }
qwen_start() { call qwen_start; echo up > $STUB_DIR/qwen; }
smoke() { healthy $1; }
alert() { call "alert $1"; }
'''


def swap(tmp, action, ds="up", qwen="up", ink="none", boots=("ok",), busy="0", ink_boot="draft", stub=STUB, **env):
    for name, text in (("ds", ds), ("qwen", qwen), ("ink", ink), ("busy", busy), ("ink_boot", ink_boot), ("calls", ""),
                       ("boots", "\n".join(boots) + "\n"), ("stub.sh", stub)):
        (tmp / name).write_text(text)
    (tmp / "results").mkdir(exist_ok=True)
    env = {**os.environ, "S": str(tmp), "SWAP_STUB": str(tmp / "stub.sh"), "STUB_DIR": str(tmp), "SWAP_DIRECT": "1",
           "TICK": "0", "IDLE_WAIT": "1", "DS_WAIT": "1", "NOW": "2026-11-30 14:00", **env}
    env.pop("MACHINE_DASH_JOB", None)
    proc = subprocess.run(["bash", str(HERE / "scripts/worker_swap.sh"), action], env=env, capture_output=True,
                          text=True, timeout=120)
    calls = [c.split(" The restore")[0] for c in (tmp / "calls").read_text().splitlines()]
    return proc.returncode, (tmp / "logs/worker-swap.log").read_text(), calls


def test_ensure_does_nothing_when_deepseek_is_up(tmp_path):
    rc, log, calls = swap(tmp_path, "ensure")
    assert (rc, calls) == (0, []), log
    assert "nothing done" in log


def test_ensure_starts_only_qwen_when_only_qwen_is_down(tmp_path):
    rc, log, calls = swap(tmp_path, "ensure", qwen="down")
    assert (rc, calls) == (0, ["drop_cache", "qwen_start"]), log
    assert "RESTORE DONE: DeepSeek up, Qwen up" in log


def test_ensure_restores_in_the_fixed_order_when_inkling_serves(tmp_path):
    rc, log, calls = swap(tmp_path, "ensure", ds="down", ink="up")
    assert rc == 0, log
    assert calls == ["ink_rm", "qwen_stop", "ds_stop", "drop_cache", "ds_start", "drop_cache", "qwen_start"]
    assert "RESTORE DONE: DeepSeek up, Qwen up" in log


def test_a_qwen_start_beside_a_running_deepseek_drops_the_page_cache_first(tmp_path):
    rc, log, calls = swap(tmp_path, "deepseek", qwen="down")
    assert (rc, calls) == (0, ["drop_cache", "qwen_start"]), log


def test_the_real_page_cache_drop_runs_the_tool_and_logs_its_line(tmp_path):
    weights = tmp_path / "weights"
    weights.mkdir()
    with open(weights / "w.safetensors", "wb") as fh:
        fh.truncate(300 * 2**20)                       # sparse: no data on the disk
    stub = STUB.replace("drop_cache() { call drop_cache; }\n", "")
    rc, log, calls = swap(tmp_path, "deepseek", qwen="down", stub=stub, CACHE_DIRS=str(weights))
    assert (rc, calls) == (0, ["qwen_start"]), log
    assert "page cache: advised 1 files (0 GiB), MemFree " in log


def test_ensure_stops_a_busy_inkling_after_the_wait(tmp_path):
    rc, log, calls = swap(tmp_path, "ensure", ds="down", ink="up", busy="2")
    assert rc == 0 and calls[0] == "ink_rm", log
    assert "Inkling stayed busy for 1 s: stop it anyway" in log


def test_a_failed_first_start_gets_a_second_try(tmp_path):
    rc, log, calls = swap(tmp_path, "deepseek", ds="down", ink="up", boots=("fail", "ok"))
    assert rc == 0, log
    assert calls == ["ink_rm", "qwen_stop", "ds_stop", "drop_cache", "ds_start", "ds_stop", "ds_start", "drop_cache",
                     "qwen_start"]


def test_a_failed_restore_sends_an_alert_and_still_starts_qwen(tmp_path):
    rc, log, calls = swap(tmp_path, "ensure", ds="down", ink="up", boots=("fail", "fail"))
    assert rc == 1, log
    assert calls[-2:] == ["qwen_start", "alert"]
    assert "RESTORE FAIL: DeepSeek DOWN, Qwen up" in log


def test_the_hold_file_stops_ensure(tmp_path):
    hold = tmp_path / "hold"
    hold.write_text("")
    rc, log, calls = swap(tmp_path, "ensure", ds="down", ink="up", HOLD=str(hold))
    assert (rc, calls) == (0, []), log


def test_inkling_replaces_an_idle_deepseek(tmp_path):
    rc, log, calls = swap(tmp_path, "inkling")
    assert (rc, calls) == (0, ["ds_stop", "ink_run draft"]), log
    assert "INKLING READY" in log


def test_inkling_falls_back_to_no_draft(tmp_path):
    rc, log, calls = swap(tmp_path, "inkling", ink_boot="nodraft")
    assert (rc, calls) == (0, ["ds_stop", "ink_run draft", "ink_run nodraft"]), log


def test_inkling_stops_nothing_in_the_hours_of_the_scheduled_jobs(tmp_path):
    for now in ("2026-11-30 05:10", "2026-11-29 09:00", "2026-11-30 23:10"):   # Monday, Sunday, the night jobs
        rc, log, calls = swap(tmp_path, "inkling", NOW=now)
        assert (rc, calls) == (2, []), log
    rc, log, calls = swap(tmp_path, "inkling", NOW="2026-11-30 05:10", FORCE="1")
    assert rc == 0 and calls[0] == "ds_stop", log


def test_inkling_stops_nothing_when_deepseek_stays_busy(tmp_path):
    rc, log, calls = swap(tmp_path, "inkling", busy="1")
    assert (rc, calls) == (2, []), log


def test_a_failed_inkling_start_restores_deepseek(tmp_path):
    rc, log, calls = swap(tmp_path, "inkling", ink_boot="never")
    assert rc == 1, log
    assert calls == ["ds_stop", "ink_run draft", "ink_run nodraft", "qwen_stop", "ds_stop", "drop_cache", "ds_start",
                     "drop_cache", "qwen_start"]
    assert "RESTORE DONE" in log
