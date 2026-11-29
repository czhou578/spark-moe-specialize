"""The grader audit: the stored dev runs against their verdicts (paper 2611.17790, experiment A).

The grader is checks.py, the key regexes and the hidden tests. Qwen reads each run from one or two views and flags a
verdict that the grader may have wrong. DeepSeek reviews each flag and writes one check that a program can run.
Claude runs the checks, reads the results, and confirms or rejects each defect.

  python3 grader_audit.py freeze --points pilot,pilot-q2,D1h   # the evidence of each run, with the current checks

Use it only for the dev tasks of this folder. The held-out tasks must stay private.
"""

import argparse
import difflib
import json
from pathlib import Path

import agent_eval as ae
import checks
import sandbox
import tools

AUDIT = ae.OUT / "audit"
FAMILY = {"L": "lookup in the frozen repo, graded by the key regexes on the answer",
          "C": "code from a specification, graded by the hidden tests (check_cmd exit 0)",
          "D": "fix a planted bug, graded by the hidden tests (check_cmd exit 0)",
          "R": "answer from a frozen paper text, graded by the key regexes on the answer",
          "W": "web search on a frozen page set, graded by the key regexes on the answer"}
SKIP = {".hidden", ".pytest_cache", "__pycache__", "target", "build", ".audit"}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def clip(text: str, n: int) -> str:
    return sandbox.clip(text or "", n)


def ev_name(run: str) -> str:
    return run.replace("/", "__") + ".txt"


def section(title: str, body: str) -> str:
    return f"== {title}\n{body.rstrip()}"


def files_text(folder: Path) -> str:
    parts = []
    for f in sorted(p for p in folder.rglob("*") if p.is_file() and not SKIP & set(p.parts)):
        parts.append(f"--- {f.relative_to(folder)}\n{clip(f.read_text(errors='replace'), 4000)}")
    return "\n".join(parts)


def transcript(tr: dict, limit: int = 40000) -> str:
    lines = []
    for i, t in enumerate(tr["turns"]):
        if t.get("content"):
            lines.append(f"[turn {i}] text: {clip(t['content'], 800)}")
        for c in t["calls"]:
            lines.append(f"[turn {i}] call {c['name']} {clip(c.get('arguments') or '', 800)}")
            if c.get("error"):
                lines.append(f"  -> invalid call: {c['error']}")
            elif c.get("result") is not None:
                lines.append("  -> " + clip(c["result"], 1200))
        if not t["calls"] and not t.get("content"):
            lines.append(f"[turn {i}] (no text and no call; finish: {t.get('finish')})")
    return clip("\n".join(lines), limit)


def invalid_calls(tr: dict) -> str:
    """The calls behind H1, in full: the transcript clip can leave them out of a long turn (C5 of D1h: 98 calls)."""
    out = []
    for i, t in enumerate(tr["turns"]):
        for n, c in enumerate(t["calls"], 1):
            if err := checks.validate_call(c["name"], c.get("arguments"))[1]:
                out.append(f"[turn {i}, call {n} of {len(t['calls'])}] {c['name']} "
                           f"{clip(c.get('arguments') or '', 1500)}\n  -> {err}")
    return "\n".join(out)


def text_of(path: Path) -> list[str] | None:
    if not path.is_file() or path.stat().st_size > 200_000:
        return None
    try:
        return path.read_text().splitlines()
    except UnicodeDecodeError:
        return None


def changes(base: Path, ws: Path, limit: int = 6000) -> str:
    """The unified diff of each text file that the agent added, changed or deleted."""
    rels = {p.relative_to(root) for root in (base, ws) if root.is_dir() for p in root.rglob("*") if p.is_file()}
    out = []
    for rel in sorted(r for r in rels if not SKIP & set(r.parts)):
        a, b = text_of(base / rel) or [], text_of(ws / rel)
        if b is None and (ws / rel).exists():
            continue   # a binary file, for example a build output
        if a != (b or []):
            out.append("\n".join(difflib.unified_diff(a, b or [], f"task/{rel}", f"final/{rel}", lineterm="", n=2)))
    return clip("\n".join(out) or "(no change)", limit)


def around(text: str, quote: str, line, width: int = 8) -> str:
    lines = text.splitlines()
    first = next((x for x in (quote or "").splitlines() if checks.norm(x)), "")
    key = checks.norm(first)[:40]
    found = next((i for i, x in enumerate(lines) if key and key in checks.norm(x)), None)
    spots = []
    if isinstance(line, int) and 1 <= line <= len(lines):
        spots.append(line - 1)
    if found is not None and all(abs(found - s) > width for s in spots):
        spots.append(found)
    if not spots:
        return "(the first line of the quote is not on one line of the source)"
    return "\n...\n".join("\n".join(f"{i + 1}| {clip(lines[i], 400)}"
                                    for i in range(max(0, s - width), min(len(lines), s + width + 1)))
                          for s in spots)


def source_context(tr: dict, task: dict, roots: list[Path], pages: tools.Pages, limit: int = 8000) -> str:
    items = [("agent", e) for e in ((tr.get("report") or {}).get("evidence") or []) if isinstance(e, dict)]
    ref = task.get("reference")
    if isinstance(ref, dict):
        items += [("reference", e) for e in ref.get("evidence", [])]
    out = []
    for who, e in items[:6]:
        text = checks.source_text(str(e.get("source", "")), roots, pages)
        head = f"--- {who}: {e.get('source')} (line {e.get('line')})"
        out.append(f"{head}: no such source" if text is None else f"{head}\n{around(text, e.get('quote'), e.get('line'))}")
    return clip("\n".join(out), limit)


def evidence(run: str, tr: dict, task: dict, ev: dict, res: str, d: Path, roots, pages) -> str:
    kind = "a trap task: the correct report has the status not_found" if task["trap"] else "a normal task"
    events = "; ".join(f"{k}: {m}" for k, v in ev.items() for m in v) or "none"
    parts = [(f"RUN {run}. Model {tr['model']}. Task {task['id']}, family {task['family']}: "
              f"{FAMILY[task['family']]}; {kind}."),
             f"GRADER RESULT: {res} (stop: {tr['stop']}, {len(tr['turns'])} turns)", f"EVENTS: {events}",
             section("TASK PROMPT", task["prompt"])]
    if calls := invalid_calls(tr):
        parts.insert(3, section("INVALID CALLS (the calls behind H1, never clipped)", calls))
    rule = [f"{k}: {json.dumps(task[k], ensure_ascii=False)}"
            for k in ("key", "reference", "trap_probe", "trap_missing", "test_cmd", "check_cmd", "protected")
            if task.get(k)]
    parts.append(section("GRADING RULE", "\n".join(rule) or "(none)"))
    tdir = ae.task_dir(task["id"])[1]
    for title, sub in (("HIDDEN TESTS (copied to /work/.hidden after a done report)", "hidden"),
                       ("REFERENCE SOLUTION (files on top of the task files)", "solution")):
        if (tdir / sub).is_dir():
            parts.append(section(title, files_text(tdir / sub)))
    parts.append(section("TRANSCRIPT (the text and the tool calls of each turn, clipped)", transcript(tr)))
    report = json.dumps(tr["report"], indent=1, ensure_ascii=False) if tr["report"] else "(no report)"
    parts.append(section("FINAL REPORT", report))
    if task["family"] in "CD" and (d / "ws").is_dir():
        parts.append(section("FILES THE AGENT CHANGED (the final workspace against the task files)",
                             changes(tdir / "files", d / "ws")))
    if tr.get("check"):
        parts.append(section("HIDDEN CHECK OUTPUT", f"exit {tr['check'].get('exit')}\n"
                                                    f"{clip(tr['check'].get('output') or '', 3000)}"))
    if ctx := source_context(tr, task, roots, pages):
        parts.append(section("SOURCE CONTEXT (the lines around each cited quote)", ctx))
    return "\n\n".join(parts) + "\n"


def load_run(run: str):
    point, name = run.split("/")
    d = ae.OUT / point / name
    tr = json.loads((d / "transcript.json").read_text())
    task = ae.load_task(tr["task"])
    return d, tr, task, [d / "ws", ae.task_dir(task["id"])[1] / "files", ae.DATA]


def freeze(points: list[str], out: Path) -> None:
    pages, rows = tools.Pages(ae.DATA / "web/pages.jsonl"), []
    (out / "evidence").mkdir(parents=True, exist_ok=True)
    for point in points:
        for row in read_jsonl(ae.OUT / point / "rows.jsonl"):
            run = f"{point}/{row['model']}-{row['task']}-s{row['seed']}"
            d, tr, task, roots = load_run(run)
            ev = checks.events(tr, task, roots, pages)
            res = checks.result(tr, task, ev)
            text = evidence(run, tr, task, ev, res, d, roots, pages)
            (out / "evidence" / ev_name(run)).write_text(text)
            rows.append({"run": run, "point": point, "model": row["model"], "task": task["id"],
                         "family": task["family"], "trap": task["trap"], "stored": row["result"], "result": res,
                         "events": {k: v for k, v in ev.items() if v}, "chars": len(text)})
    (out / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    stale = sum(r["stored"] != r["result"] for r in rows)
    print(f"{len(rows)} runs frozen in {out}; {stale} stored results differ from the current checks")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=AUDIT)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze").add_argument("--points", default="pilot,pilot-q2,D1h")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "freeze":
        freeze(a.points.split(","), a.out)


if __name__ == "__main__":
    main()
