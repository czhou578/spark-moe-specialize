import json

import pytest

import harness_loop as hl


@pytest.fixture
def loop(tmp_path, monkeypatch):
    monkeypatch.setattr(hl, "LOOP", tmp_path)
    (tmp_path / "candidates").mkdir()

    def cand(cid, results, harness=None):
        (tmp_path / "candidates" / f"{cid}.json").write_text(json.dumps(harness or {"system": cid}))
        (tmp_path / f"{cid}-sel").mkdir()
        (tmp_path / f"{cid}-sel" / "rows.jsonl").write_text("".join(
            json.dumps({"result": r, "task": hl.SELECTION[i % 8]}) + "\n" for i, r in enumerate(results))
            + json.dumps({"result": "pass", "task": "L1"}) + "\n")   # another task: not counted
    return cand


def results(passes, halluc=0):
    return ["pass"] * passes + ["hallucination"] * halluc + ["wrong"] * (24 - passes - halluc)


def test_scores_best_and_first_share(loop):
    loop("h0", results(10, 4))
    loop("h1", results(16, 1))
    loop("h2", results(18, 2))
    loop("h3", results(18, 1))
    loop("h4", results(5)[:20])   # incomplete: not a candidate yet
    assert hl.candidates() == ["h0", "h1", "h2", "h3"]
    assert hl.scores("h0") == {"n": 24, "pass": 10, "wrong": 10, "hallucination": 4, "stopped": 0, "server_error": 0}
    assert hl.best(hl.candidates()) == "h3"   # the same passes as h2, fewer hallucinations
    f = hl.first_share(hl.candidates())
    assert f["share"] == 0.75 and f["verdict"] == "claim holds" and f["gains"]["h2"] == 8
    assert "pass 10/24, hallucination 4" in hl.score_text(hl.scores("h0"))


def test_first_share_verdicts(loop):
    loop("h0", results(10))
    loop("h1", results(11))
    assert hl.first_share(["h0", "h1"])["verdict"].startswith("no gain")
    loop("h2", results(16))
    assert hl.first_share(["h0", "h1", "h2"]) | {"gains": None} == {"gains": None, "share": 0.167,
                                                                    "verdict": "claim fails"}


def test_suspects():
    h = {"system": "Run the tests, then check parse_order() in order.py and the LRU cache.", "nudge": "x"}
    assert hl.suspects(h, {"parse_order", "order.py", "lru_cache"}) == ["order.py", "parse_order"]
