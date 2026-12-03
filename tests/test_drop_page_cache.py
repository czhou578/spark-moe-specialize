"""tools/drop_page_cache.py: which files get the DONTNEED advice. The files are sparse, so the test writes no data."""

import subprocess
import sys
from pathlib import Path

import drop_page_cache

TOOL = Path(__file__).resolve().parent.parent / "tools/drop_page_cache.py"


def sparse(path, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.truncate(size)


def test_only_large_regular_files_count_and_a_link_is_skipped(tmp_path):
    sparse(tmp_path / "hub/blobs/big", 300 * 2**20)
    sparse(tmp_path / "hub/blobs/small", 1024)
    (tmp_path / "hub/snapshots").mkdir(parents=True)
    (tmp_path / "hub/snapshots/model.safetensors").symlink_to(tmp_path / "hub/blobs/big")
    sparse(tmp_path / "data/w.safetensors", 256 * 2**20)
    assert drop_page_cache.drop([tmp_path / "hub", tmp_path / "data"]) == (2, 556 * 2**20)


def test_a_missing_folder_is_skipped(tmp_path):
    assert drop_page_cache.drop([tmp_path / "none"]) == (0, 0)


def test_the_command_prints_one_line_and_exits_0(tmp_path):
    sparse(tmp_path / "w", 300 * 2**20)
    proc = subprocess.run([sys.executable, "-I", str(TOOL), str(tmp_path), str(tmp_path / "none")],
                          capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.startswith("page cache: advised 1 files (0 GiB), MemFree ")
