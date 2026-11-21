"""JSON Lines persistence helpers.

Every stage writes its output to disk (report, Table 4.8) so that later stages
can run without repeating earlier ones, and so the user can hand the files back
for analysis.

Robustness for long runs on a laptop:

* whole-file writes are ATOMIC (temporary file + rename), so an interrupted
  write never leaves a half-written artefact that a later stage would trust;
* append-only logs (response cache, checkpoints, review log) tolerate a
  truncated LAST line -- the trace of a process killed in the middle of an
  append -- and skip it with a warning instead of failing on every later run;
* file operations are retried briefly on ``PermissionError``: sync clients
  such as OneDrive lock files for a moment while uploading them.
"""

from __future__ import annotations

import gzip
import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Type, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


def _open(path: Path, mode: str):
    """Open a text file, transparently handling ``.gz``."""
    if str(path).endswith(".gz"):
        return gzip.open(path, mode + "t", encoding="utf-8")
    return open(path, mode, encoding="utf-8")


def _to_jsonable(record: Any) -> Any:
    return record.model_dump(mode="json") if isinstance(record, BaseModel) else record


def retry_on_lock(operation: Callable[[], Any], attempts: int = 8, delay: float = 0.25) -> Any:
    """Run ``operation``, retrying on ``PermissionError`` (a file locked by a
    sync client or an antivirus scan on Windows)."""
    for attempt in range(attempts):
        try:
            return operation()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay * (attempt + 1))


def atomic_write(path: str | Path, writer: Callable[[Path], None]) -> Path:
    """Write via ``writer(temporary_path)`` and atomically move it into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        writer(temporary)
        retry_on_lock(lambda: os.replace(temporary, path))
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
    return path


def write_jsonl(records: Iterable[Any], path: str | Path) -> Path:
    """Write dicts or Pydantic models, one JSON object per line (atomically)."""
    rows = [json.dumps(_to_jsonable(record), ensure_ascii=False) for record in records]

    def writer(temporary: Path) -> None:
        # The temporary name does not end in .gz, so choose the opener from the target.
        opener = gzip.open(temporary, "wt", encoding="utf-8") if str(path).endswith(".gz") \
            else open(temporary, "w", encoding="utf-8")
        with opener as handle:
            for row in rows:
                handle.write(row + "\n")

    return atomic_write(path, writer)


def append_jsonl(record: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_to_jsonable(record), ensure_ascii=False) + "\n"

    def append() -> None:
        with _open(path, "a") as handle:
            handle.write(line)
            handle.flush()

    retry_on_lock(append)


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield one object per line.

    A malformed LAST line is skipped with a warning (an append that was cut
    off); a malformed line anywhere else is real corruption and raises.
    """
    path = Path(path)
    with _open(path, "r") as handle:
        pending: tuple[int, str] | None = None
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            if pending is not None:
                yield _parse_line(path, *pending)
            pending = (number, line)
        if pending is not None:
            try:
                yield json.loads(pending[1])
            except json.JSONDecodeError:
                warnings.warn(f"{path}: ignoring a truncated last line ({pending[0]}); it was probably cut off "
                              "by an interrupted write.", RuntimeWarning, stacklevel=2)


def _parse_line(path: Path, number: int, line: str) -> dict:
    try:
        return json.loads(line)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}, line {number}: invalid JSON ({exc.msg}). The file is corrupted; restore it "
                         "or delete it to rebuild this stage.") from exc


def read_jsonl(path: str | Path, model: Type[T] | None = None) -> list[Any]:
    """Read a JSONL file; validate every line against ``model`` when given."""
    rows = list(iter_jsonl(path))
    return [model.model_validate(r) for r in rows] if model else rows


def write_json(data: Any, path: str | Path) -> Path:
    text = json.dumps(_to_jsonable(data), ensure_ascii=False, indent=2)
    return atomic_write(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def write_text(text: str, path: str | Path) -> Path:
    return atomic_write(path, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
