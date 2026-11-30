"""Small helpers shared by the notebooks.

The notebooks are deliberately thin: every stage is implemented once, in the
package, and the notebooks call it, explain it and display the results.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from .config import Settings
from .pipeline import Pipeline


def find_repo_root(start: Optional[Path] = None) -> Path:
    """Walk upwards until the directory that holds ``pyproject.toml``."""
    here = (start or Path.cwd()).resolve()
    for directory in (here, *here.parents):
        if (directory / "pyproject.toml").exists() and (directory / "src" / "ragspector").exists():
            return directory
    return here


def open_pipeline(config: Optional[str] = None, quiet: bool = False) -> Pipeline:
    """Create the pipeline for a notebook.

    * changes the working directory to the repository root, so relative paths
      such as ``data/wikipedia`` mean the same thing in every notebook;
    * loads ``.env`` (API keys never appear in a notebook cell);
    * reads the configuration from ``config`` or from the environment variable
      ``RAGSPECTOR_CONFIG`` (default: ``configs/wikipedia.toml``);
    * ``RAGSPECTOR_DATA_ROOT`` puts the artefacts in ``<root>/<config name>`` (one
      directory per experiment); ``RAGSPECTOR_DATA_DIR`` overrides the artefact
      directory for every config. The pipeline refuses a directory that another
      configuration built.
    """
    root = find_repo_root()
    os.chdir(root)
    if not os.environ.get("RAGSPECTOR_NO_DOTENV"):
        try:
            from dotenv import load_dotenv

            load_dotenv(root / ".env")   # never overrides variables that are already set
        except Exception:
            pass
    config = config or os.environ.get("RAGSPECTOR_CONFIG") or "configs/wikipedia.toml"
    settings = Settings.load(config)
    override = ""
    if os.environ.get("RAGSPECTOR_DATA_ROOT"):
        # One sub-directory per experiment: <root>/wikipedia, <root>/hotpotqa, ...
        settings.data_dir = str(Path(os.environ["RAGSPECTOR_DATA_ROOT"]) / settings.name)
        override = "  (RAGSPECTOR_DATA_ROOT/<config name>)"
    if os.environ.get("RAGSPECTOR_DATA_DIR"):
        settings.data_dir = os.environ["RAGSPECTOR_DATA_DIR"]
        override = ("  (RAGSPECTOR_DATA_DIR overrides the config for EVERY experiment; "
                    "use RAGSPECTOR_DATA_ROOT to keep experiments apart)")
    if os.environ.get("RAGSPECTOR_N_SEEDS"):
        settings.experiment.n_seeds = int(os.environ["RAGSPECTOR_N_SEEDS"])
    if not quiet:
        print(f"repository root : {root}")
        print(f"configuration   : {config}  (name = {settings.name})")
        print(f"artefacts       : {settings.data_dir}{override}")
        print(f"knowledge base  : {settings.kb.source}, embedder = {settings.kb.embedder}, store = {settings.kb.vector_store}")
        print(f"target generator: {settings.target.generator} (prompt {settings.target.prompt_version}); "
              f"judge = {settings.judge.kind}")
        for warning in environment_warnings(settings, root):
            print("NOTE:", warning)
    return Pipeline(settings, log=None if quiet else print)


def environment_warnings(settings: Settings, root: Path) -> list[str]:
    """Problems that would only surface hours into a run."""
    warnings = []
    prefix = settings.target.env_prefix
    if settings.target.generator == "llm" and not os.environ.get(f"{prefix}_MODEL"):
        warnings.append(f"{prefix}_MODEL is not set: copy .env.example to .env in {root} and fill it in "
                        "(notebook 01 does not need it; notebooks 02-04 do).")
    data_dir = (root / settings.data_dir).resolve()
    if "onedrive" in str(data_dir).lower() and settings.kb.source != "synthetic":
        warnings.append("the artefacts are written inside a OneDrive folder. The index (~300 MB) and the response "
                        "cache are rewritten often; pause OneDrive syncing during the run or set "
                        "RAGSPECTOR_DATA_DIR to a folder outside OneDrive.")
    return warnings


def frame(rows: Sequence[dict[str, Any]], columns: Optional[Sequence[str]] = None):
    """Rows -> pandas DataFrame (for nicely rendered notebook tables)."""
    import pandas as pd

    table = pd.DataFrame(list(rows))
    return table[list(columns)] if columns else table


def show_figure(path: str | Path):
    """Display a saved PNG in the notebook."""
    from IPython.display import Image, display

    display(Image(filename=str(path)))


#: Artefacts that are large and can be rebuilt; they are left out of the bundle.
_EXCLUDE = ("index", "cache")
#: Large raw inputs (the streamed snapshot) -- the small statistics next to them are kept.
_EXCLUDE_FILES = ("articles.jsonl.gz", "articles.jsonl.gz.partial")


def bundle_outputs(settings: Settings, destination: Optional[str | Path] = None) -> Path:
    """Zip every result file of a run (without the index, raw articles and cache).

    The archive is what you hand back for analysis: it contains the knowledge-base
    statistics, benchmark, baselines, probe pool, review log, outcome table,
    policy comparison, audit trace, Reliability Card and the run manifest. It
    never contains ``.env`` or an API key (the manifest records models, not keys).
    """
    data_dir = Path(settings.data_dir)
    destination = Path(destination) if destination else data_dir / f"ragspector_outputs_{settings.name}.zip"
    partial = destination.with_name(destination.name + ".partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(data_dir.rglob("*")):
            if not path.is_file() or path in (destination, partial) or path.suffix in (".zip", ".sqlite", ".partial"):
                continue
            relative = path.relative_to(data_dir)
            if relative.parts[0] in _EXCLUDE or path.name in _EXCLUDE_FILES or path.name.startswith("."):
                continue
            archive.write(path, arcname=str(Path(settings.name) / relative))
    os.replace(partial, destination)
    return destination


def describe_bundle(path: str | Path) -> list[dict[str, Any]]:
    with zipfile.ZipFile(path) as archive:
        return [{"file": info.filename, "kB": round(info.file_size / 1024, 1)} for info in archive.infolist()]


def percent(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def first(items: Iterable[Any], n: int = 5) -> list[Any]:
    out = []
    for item in items:
        out.append(item)
        if len(out) >= n:
            break
    return out
