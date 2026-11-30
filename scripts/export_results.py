"""Copy finished runs from the data folder into ``results/`` so they can be shared with the code.

    python scripts/export_results.py --data-root C:/ragspector-data --runs wikipedia hotpotqa

Each exported run keeps the pipeline's folder layout (benchmark/, candidates/, results/,
experiments/, audit/, reports/, cache/), so ``ragspector serve --data-dir results`` shows it in the
dashboard and every number can be traced back to the recorded model answers. Left out: the search
index and the raw article dump (hundreds of MB, rebuilt by notebook 01), zip bundles and local
databases. No API key is ever stored in a run folder; the script refuses to copy one that looks
like it contains a key.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

SKIP_DIRS = {"index"}
SKIP_FILES = {"articles.jsonl.gz"}
SKIP_SUFFIXES = {".zip", ".partial", ".sqlite", ".sqlite3"}
KEY_PATTERN = re.compile(rb"sk-or-v1-[0-9a-f]{20,}|sk-ant-[A-Za-z0-9_-]{20,}|hf_[A-Za-z0-9]{30,}")


def _retry(action, attempts: int = 10):
    """Synced folders (OneDrive, Dropbox) briefly lock files they are uploading: retry."""
    for attempt in range(attempts):
        try:
            return action()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.5 * (attempt + 1))


def export_run(source: Path, target: Path) -> tuple[int, int]:
    """Mirror ``source`` into ``target`` file by file (overwrite in place, then drop stale files).

    Never deletes the whole target first, so an interrupted export leaves the previous copy usable."""
    if not (source / "run_manifest.json").exists():
        raise SystemExit(f"{source} has no run_manifest.json: is the run finished?")
    selected = {}
    for path in sorted(source.rglob("*")):
        rel = path.relative_to(source)
        if not path.is_file() or rel.parts[0] in SKIP_DIRS or path.name in SKIP_FILES or path.suffix in SKIP_SUFFIXES:
            continue
        data = path.read_bytes()
        if KEY_PATTERN.search(data):  # check everything before writing anything
            raise SystemExit(f"refusing to export {path}: it looks like it contains an API key")
        selected[rel] = data
    size = 0
    for rel, data in selected.items():
        destination = target / rel
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists() or destination.read_bytes() != data:
            _retry(lambda: destination.write_bytes(data))
        size += len(data)
    if target.exists():
        for path in sorted(target.rglob("*"), reverse=True):
            rel = path.relative_to(target)
            if path.is_file() and rel not in selected and path.suffix not in SKIP_SUFFIXES:
                _retry(path.unlink)
            elif path.is_dir() and not any(path.iterdir()):
                try:
                    path.rmdir()
                except OSError:
                    pass  # an empty folder held open by a sync client is harmless
    return len(selected), size


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", default="data", help="folder that holds the run folders")
    parser.add_argument("--runs", nargs="+", required=True, help="run folder names, e.g. wikipedia hotpotqa")
    parser.add_argument("--out", default="results", help="destination folder (default: results)")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for run in args.runs:
        files, size = export_run(Path(args.data_root) / run, out / run)
        print(f"{run}: {files} files, {size / 1e6:.1f} MB -> {out / run}")


if __name__ == "__main__":
    main()
