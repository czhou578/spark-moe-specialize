import grader_audit as ga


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


def test_invalid_calls_lists_each_h1_call():
    ok = {"name": "run", "arguments": '{"command": "ls"}'}
    bad = {"name": "write_file", "arguments": "{}"}
    tr = {"turns": [{"calls": [ok] * 97 + [bad]}]}
    text = ga.invalid_calls(tr)
    assert text.startswith("[turn 0, call 98 of 98] write_file {}") and "'path' is a required property" in text
    assert ga.invalid_calls({"turns": [{"calls": [ok]}]}) == ""
