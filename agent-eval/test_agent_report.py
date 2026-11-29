"""Tests of agent_report.py on synthetic rows."""

import json

import pytest

import agent_eval as ae
import agent_report as rep


def row(task, seed, result, model="qwen", family="L", secs=10.0):
    return {"task": task, "seed": seed, "result": result, "model": model, "family": family, "seconds": secs,
            "events": {"H1": 0, "H2": int(result == "hallucination"), "H3": 0, "H4": 0}, "prompt_tokens_first": 1000}


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setattr(ae, "OUT", tmp_path)
    monkeypatch.setattr(ae, "S", tmp_path)

    def write(name, rows, low=5000):
        (tmp_path / name).mkdir()
        (tmp_path / name / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        meta = {"mix": {"qwen": 1}, "ctx": 0, "seeds": 2, "start": 0, "end": 1, "lowest_available_mb": low}
        (tmp_path / name / "point.json").write_text(json.dumps(meta))
    return write


def test_summary():
    s = rep.summary([row("L1", 0, "pass"), row("L1", 1, "hallucination", secs=30), row("L2", 0, "wrong")])
    assert s["runs"] == 3 and round(s["pass"], 1) == 33.3 and s["events"]["H2"] == 1 and s["median_s"] == 10
    assert s["bursts"] == 0 and s["loops"] == 0   # rows before 2026-11-15 have no call stats
    s = rep.summary([row("L1", 0, "pass") | {"max_calls_turn": 57, "repeat_calls": 9}])
    assert s["bursts"] == 1 and s["loops"] == 1


def test_diff_uses_common_tasks():
    ref = [row("L1", 0, "pass"), row("L1", 1, "pass"), row("L2", 0, "pass"), row("L9", 0, "wrong")]
    new = [row("L1", 0, "pass"), row("L1", 1, "hallucination"), row("L2", 0, "pass")]
    d, lo, hi = rep.diff(new, ref, "pass")
    assert d == -25.0 and lo <= d <= hi   # L1: 50 points down, L2: no change; L9 is not common
    assert rep.diff(new, ref, "hallucination")[0] == 25.0


def test_table_and_gates(out):
    out("Q1", [row(f"L{i}", s, "pass") for i in range(1, 9) for s in range(2)])
    out("Q4", [row(f"L{i}", s, "hallucination" if i == 1 else "pass") for i in range(1, 9) for s in range(2)],
        low=2500)
    text = rep.table("Q4", "Q1")
    assert "| qwen | all | 16 | 87.5% | 12.5% |" in text
    # G1 and G2 fail (12.5 points), G3 passes, G4 fails at 2500 MB
    assert "| qwen | +12.5 (+0.0 to +37.5) | -12.5 (-37.5 to +0.0) | FAIL | FAIL | pass | FAIL |" in text


def test_show(tmp_path):
    tr = {"task": "L1", "model": "qwen", "seed": 0, "ctx": 0, "result": "pass", "stop": "report", "seconds": 3,
          "events": {}, "report": {"status": "done"}, "turns": [{"finish": "tool_calls", "usage": {}, "seconds": 1,
          "reasoning": "hmm", "content": None, "calls": [{"name": "grep", "arguments": "{}", "error": "bad",
                                                           "result": "error"}]}]}
    (tmp_path / "transcript.json").write_text(json.dumps(tr))
    text = rep.show(tmp_path)
    assert "[reasoning] hmm" in text and "[call] grep {}  INVALID: bad" in text


def test_other_model_names(out):
    out("D1", [row(f"L{i}", 0, "pass", model="deepseek") for i in range(1, 5)])
    out("D1h", [row(f"L{i}", 0, "wrong" if i == 1 else "pass", model="deepseek-high") for i in range(1, 5)])
    assert "| deepseek-high vs deepseek | +0.0 (" in rep.table("D1h", "D1") and "| -25.0 (" in rep.table("D1h", "D1")


def test_pair_models():
    assert rep.pair_models({"deepseek-high"}, {"qwen", "deepseek"}) == [("deepseek-high", "deepseek")]
    assert rep.pair_models({"qwen", "deepseek-high"}, {"qwen", "deepseek"}) == [
        ("deepseek-high", "deepseek"), ("qwen", "qwen")]
    assert rep.pair_models({"qwen"}, {"qwen", "qwen-big"}) == [("qwen", "qwen")]
    assert rep.pair_models({"a"}, {"b"}) == [("a", "b")]          # one model each: the old rule
    assert rep.pair_models({"a", "c"}, {"b", "d"}) == []
    assert rep.pair_models({"deepseekx"}, {"deepseek", "qwen"}) == []   # a prefix needs the dash


def test_other_model_names_against_a_mixed_point(out):
    out("P", [row(f"L{i}", 0, "pass", model=m) for i in range(1, 5) for m in ("qwen", "deepseek")])
    out("D1h", [row(f"L{i}", 0, "wrong" if i == 1 else "pass", model="deepseek-high") for i in range(1, 5)])
    text = rep.table("D1h", "P")
    assert "| deepseek-high vs deepseek | +0.0 (" in text and "| -25.0 (" in text and "| qwen" not in text.split("Against")[1]


def test_json_report(out, tmp_path):
    out("P1", [row("L1", s, "pass") | {"set": "heldout", "stop": "report"} for s in range(2)]
        + [row("L2", 0, "wrong"), row("L3", 0, "pass")])
    (tmp_path / "P1" / "qwen-L1-s0").mkdir()
    turns = [{"usage": {"prompt_tokens": p}} for p in (150, 250, 330)]
    (tmp_path / "P1" / "qwen-L1-s0" / "transcript.json").write_text(json.dumps({"turns": turns}))
    r = rep.report("P1", block=100)
    g = {(x["set"], x["family"]): x for x in r["groups"]}
    assert set(g) == {("all", "all"), ("all", "L"), ("dev", "all"), ("dev", "L"), ("heldout", "all"), ("heldout", "L")}
    assert g["heldout", "all"]["pass"] == {"rate": 100.0, "lo": 100.0, "hi": 100.0} and g["heldout", "L"]["runs"] == 2
    a = g["all", "all"]
    assert a["tasks"] == 3 and a["pass"]["lo"] <= round(200 / 3, 1) == a["pass"]["rate"] <= a["pass"]["hi"]
    assert r["cache"]["qwen"] == {"block_size": 100, "prompt_tokens": 730, "best_hits": 300, "best_rate": 41.1}
