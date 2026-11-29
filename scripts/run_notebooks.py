"""Run the experiment notebooks one after another, unattended and resumable.

    python scripts/run_notebooks.py --config configs/hotpotqa.toml --data-root C:/ragspector-data
    python scripts/run_notebooks.py --config configs/wikipedia.toml --data-root C:/ragspector-data --from 02 --to 06
    python scripts/run_notebooks.py --config configs/mock.toml --data-root data --notebooks 00

What it does
  * executes COPIES of the notebooks (in <data-root>/<name>_notebooks/), so the committed notebooks and
    their saved outputs are never changed; the copies keep their outputs for reading afterwards;
  * writes the run's data to <data-root>/<name>/ (the folder the notebooks would use with
    RAGSPECTOR_DATA_ROOT=<data-root>);
  * records every finished notebook in <data-root>/<name>_state.json and skips it next time, and the
    pipeline itself resumes inside a stage, so after a crash, a reboot or a daily API limit just run
    the same command again;
  * starts Ollama if a notebook needs a model and the server is not running (local setup only);
  * appends everything to <data-root>/<name>_log.txt.

Only one run at a time: a lock file in <data-root> stops a second copy from starting.
Needs: the virtual environment active (nbformat, nbclient, ipykernel are in requirements.txt).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ALL = ["00_quickstart_mock", "01_build_knowledge_base", "02_benchmark_and_baseline", "03_probe_generation_and_review",
       "04_outcome_table", "05_policy_comparison", "06_reliability_card", "07_ragtruth_validation"]
NEEDS_MODEL = {"02_benchmark_and_baseline", "03_probe_generation_and_review", "04_outcome_table"}


def config_name(config: Path) -> str:
    for line in config.read_text(encoding="utf-8").splitlines():
        if line.strip().startswith("name"):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise SystemExit(f"{config}: no 'name = ...' line")


def ollama_up(url: str) -> bool:
    try:
        urllib.request.urlopen(url.rstrip("/").removesuffix("/v1") + "/api/tags", timeout=5)
        return True
    except Exception:
        return False


def ensure_model(url: str) -> bool:
    if "localhost" not in url and "127.0.0.1" not in url:
        return True                                           # a hosted endpoint: nothing to start
    if ollama_up(url):
        return True
    for exe in ["ollama", str(Path.home() / "AppData/Local/Programs/Ollama/ollama.exe")]:
        try:
            subprocess.Popen([exe, "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            break
        except Exception:
            continue
    for _ in range(30):
        time.sleep(2)
        if ollama_up(url):
            return True
    return False


def target_url() -> str:
    env = REPO / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("RAGSPECTOR_TARGET_BASE_URL="):
                return line.split("=", 1)[1].strip()
    return os.environ.get("RAGSPECTOR_TARGET_BASE_URL", "http://localhost:11434/v1")


def pid_alive(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    import ctypes
    handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
    if not handle:
        return False
    code = ctypes.c_ulong()
    ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
    ctypes.windll.kernel32.CloseHandle(handle)
    return code.value == 259


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/wikipedia.toml")
    parser.add_argument("--data-root", default="data", help="folder that receives <name>/ and <name>_notebooks/")
    parser.add_argument("--from", dest="first", default="01", help="first notebook number (default 01)")
    parser.add_argument("--to", dest="last", default="06", help="last notebook number (default 06)")
    parser.add_argument("--notebooks", nargs="*", help="explicit notebook numbers, e.g. 05 06 (overrides --from/--to)")
    parser.add_argument("--force", action="store_true", help="re-run notebooks that are marked done")
    args = parser.parse_args()

    config = (REPO / args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    name = config_name(config)
    root = Path(args.data_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    data, copies = root / name, root / f"{name}_notebooks"
    state_path, log_path, lock = root / f"{name}_state.json", root / f"{name}_log.txt", root / "RUN.lock"
    wanted = args.notebooks or [f"{n:02d}" for n in range(int(args.first), int(args.last) + 1)]
    notebooks = [nb for nb in ALL if nb[:2] in wanted]

    def log(msg: str) -> None:
        line = f"{dt.datetime.now():%Y-%m-%d %H:%M} | {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    if lock.exists():
        try:
            info = json.loads(lock.read_text(encoding="utf-8"))
        except Exception:
            info = {}
        if info.get("pid") and pid_alive(int(info["pid"])):
            log(f"another run is active ({info.get('what', '?')}, pid {info['pid']}) -- not starting a second one.")
            return 2
    lock.write_text(json.dumps({"pid": os.getpid(), "what": f"run_notebooks.py {name}",
                                "started": f"{dt.datetime.now():%Y-%m-%d %H:%M}"}), encoding="utf-8")
    try:
        state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"done": []}
        copies.mkdir(exist_ok=True)
        data.mkdir(exist_ok=True)
        env = {**os.environ, "PYTHONUTF8": "1", "RAGSPECTOR_CONFIG": str(config.relative_to(REPO)).replace("\\", "/")
               if config.is_relative_to(REPO) else str(config),
               "RAGSPECTOR_DATA_DIR": str(data).replace("\\", "/"), "RUN_NB_CWD": str(REPO / "notebooks")}
        runner = REPO / "scripts" / "run_notebook.py"
        log(f"=== {name}: notebooks {', '.join(nb[:2] for nb in notebooks)} | config {config.name} | data {data}")
        for nb in notebooks:
            if nb in state["done"] and not args.force:
                log(f"{nb}: already done, skipped (use --force to re-run)")
                continue
            if nb in NEEDS_MODEL and not ensure_model(target_url()):
                log(f"{nb}: the model server is not reachable -- stopping. Start Ollama (or fix .env) and run again.")
                return 1
            copy = copies / f"{nb}.ipynb"
            if not copy.exists() or args.force:
                shutil.copy2(REPO / "notebooks" / f"{nb}.ipynb", copy)
            log(f"{nb}: running ...")
            with log_path.open("a", encoding="utf-8") as f:
                rc = subprocess.run([sys.executable, "-u", str(runner), str(copy)], cwd=str(REPO), env=env,
                                    stdout=f, stderr=subprocess.STDOUT).returncode
            if rc != 0:
                log(f"{nb}: stopped with an error (see the log above this line). Progress is saved; run again to continue.")
                return 1
            if nb not in state["done"]:
                state["done"].append(nb)
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            log(f"{nb}: DONE")
        log(f"ALL REQUESTED NOTEBOOKS DONE. Data: {data}  Executed notebooks: {copies}")
        return 0
    finally:
        try:
            if json.loads(lock.read_text(encoding="utf-8")).get("pid") == os.getpid():
                lock.unlink()
        except Exception:
            pass


if __name__ == "__main__":
    sys.exit(main())
