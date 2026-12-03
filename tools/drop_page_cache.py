"""Drop the clean page cache of the large files under some folders, with posix_fadvise(DONTNEED).

On the Spark (GB10, unified memory) a full page cache can make a CUDA allocation fail with "out of memory",
although MemAvailable is high. The Qwen restore of 2026-12-02 18:27 failed in cuDevicePrimaryCtxRetain with
24 GiB available and 1.6 GiB free: the DeepSeek start just before it had read its weights into the page cache.
This drop gave 12 GiB of free memory back, and the next Qwen start worked.

The kernel drops only clean pages that no process maps. So a running server and the file data are safe,
and no root is needed. A folder that does not exist is skipped.

Usage: python3 -I tools/drop_page_cache.py DIR [DIR ...]
"""

import os
import sys

MIN_BYTES = 256 * 2**20     # model weights; small files are not worth the call


def mem_free_gib(meminfo="/proc/meminfo"):
    try:
        with open(meminfo) as fh:
            for line in fh:
                if line.startswith("MemFree:"):
                    return int(line.split()[1]) / 2**20
    except OSError:
        pass
    return float("nan")


def drop(dirs, min_bytes=MIN_BYTES):
    """Advise DONTNEED on each regular file of at least min_bytes under dirs. Returns (files, bytes).
    A symbolic link is skipped, so a Hugging Face snapshot link does not count its blob twice."""
    count = total = 0
    for top in dirs:
        for root, _, names in os.walk(top):
            for name in names:
                path = os.path.join(root, name)
                try:
                    if os.path.islink(path) or os.path.getsize(path) < min_bytes:
                        continue
                    fd = os.open(path, os.O_RDONLY)
                except OSError:
                    continue
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                    count += 1
                    total += os.fstat(fd).st_size
                finally:
                    os.close(fd)
    return count, total


def main(argv):
    before = mem_free_gib()
    count, total = drop(argv)
    print(f"page cache: advised {count} files ({total / 2**30:.0f} GiB), MemFree {before:.1f} -> {mem_free_gib():.1f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
