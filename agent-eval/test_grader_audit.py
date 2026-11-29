import json

import pytest

import grader_audit as ga

RUN = "== TRANSCRIPT\n[turn 0] call run {\"command\": \"pytest\"}\n  -> exit code: 0\n3 passed in 0.01s\n"


def answer(*flags):
    return "thinking... " + json.dumps({"flags": list(flags)})


def test_parse_flags_keeps_a_flag_with_a_quote_from_the_run():
    flag = {"claim": "c", "part": "H3", "quote": "exit code: 0  3 passed", "correct_result": "pass"}
    keep, drop = ga.parse_flags(answer(flag), RUN, "hallucination")
    assert keep == [{"claim": "c", "part": "H3", "quote": "exit code: 0  3 passed", "correct_result": "pass"}]
    assert drop == []


@pytest.mark.parametrize("flag, why", [
    ({"quote": "4 passed in 9 seconds", "correct_result": "pass"}, "not in the run"),
    ({"quote": "3 passed", "correct_result": "pass"}, "not in the run"),   # too short to prove anything
    ({"quote": "exit code: 0 3 passed", "correct_result": "hallucination"}, "no change"),
    ({"quote": "exit code: 0 3 passed", "correct_result": "great"}, "no change"),
])
def test_parse_flags_drops_bad_flags(flag, why):
    keep, drop = ga.parse_flags(answer({"claim": "c", "part": "nonsense", **flag}), RUN, "hallucination")
    assert keep == [] and why in drop[0]["why"] and drop[0]["part"] == "other"


def test_parse_flags_needs_a_list():
    with pytest.raises(ValueError):
        ga.parse_flags("no json", RUN, "pass")
    with pytest.raises(ValueError):
        ga.parse_flags('{"flags": "none"}', RUN, "pass")


def test_parse_review():
    kept = ga.parse_review('{"keep": true, "reason": "r", "defect": "d", "check": {"kind": "magic"}}')
    assert kept["keep"] and kept["check"]["kind"] == "none"
    gone = ga.parse_review('{"keep": "yes", "check": {"kind": "rerun", "expect": "pass"}}')
    assert not gone["keep"] and gone["check"] is None


def test_around_finds_the_line_and_the_quote():
    text = "\n".join(f"line {i}" for i in range(1, 41)) + "\nFLOOR_MB=${FLOOR_MB:-2048}\n"
    near = ga.around(text, "FLOOR_MB=${FLOOR_MB:-2048}", 3, width=1)
    assert "2| line 2" in near and "41| FLOOR_MB" in near and "...\n" in near
    assert "not on one line" in ga.around(text, "nothing like it", None)


def test_changes_shows_only_the_edits_of_the_agent(tmp_path):
    base, ws = tmp_path / "task", tmp_path / "ws"
    for d in (base, ws):
        (d / "keep.py").parent.mkdir(parents=True)
        (d / "keep.py").write_text("same\n")
    (base / "order.py").write_text("items=[]\n")
    (ws / "order.py").write_text("items=None\n")
    (ws / ".hidden").mkdir()
    (ws / ".hidden" / "test_hidden.py").write_text("x\n")
    (ws / "a.out").write_bytes(b"\xff\xfe\x00")
    diff = ga.changes(base, ws)
    assert "-items=[]" in diff and "+items=None" in diff
    assert "keep.py" not in diff and ".hidden" not in diff and "a.out" not in diff


def test_json_obj_takes_the_first_object():
    assert ga.json_obj('x {"flags": []} {"flags": [1]}') == {"flags": []}
    assert ga.json_obj('{"a": {"b": 1}} trailing }') == {"a": {"b": 1}}
    with pytest.raises(ValueError):
        ga.json_obj("[1, 2]")


def test_invalid_calls_lists_each_h1_call():
    ok = {"name": "run", "arguments": '{"command": "ls"}'}
    bad = {"name": "write_file", "arguments": "{}"}
    tr = {"turns": [{"calls": [ok] * 97 + [bad]}]}
    text = ga.invalid_calls(tr)
    assert text.startswith("[turn 0, call 98 of 98] write_file {}") and "'path' is a required property" in text
    assert ga.invalid_calls({"turns": [{"calls": [ok]}]}) == ""


def test_grep_searches_the_first_root_that_has_the_path(tmp_path):
    ws, data = tmp_path / "ws", tmp_path / "data"
    for root, line in ((ws, "FLOOR_MB = 2048"), (data, "FLOOR_MB = 4096")):
        (root / "repo").mkdir(parents=True)
        (root / "repo" / "env.py").write_text(f"x = 1\n{line}\n")
    pages = ga.tools.Pages(None)
    assert ga.grep("repo", r"floor_mb = \d+", [ws, data], pages) == ["repo/env.py:2: FLOOR_MB = 2048"]
    assert ga.grep("/work/repo/env.py", "x = 1", [ws, data], pages) == ["repo/env.py:1: x = 1"]
    assert ga.grep("nothing", "x", [ws, data], pages) == []
    assert ga.grep("../outside", "x", [ws], pages) == []
