# How to run RAGspector on your own laptop

This guide takes you from a fresh Windows laptop to (1) the tests and the demo, (2) the dashboard with the
finished results, and (3) a complete re-run of an experiment with a real model. Linux and macOS commands
are given where they differ. Read [bunny.md](bunny.md) first if you want to know *what* the project does;
this file only says *how to run it*.

Nothing here needs an API key or a paid service. The recorded experiments used a local Ollama server.

---

## 0. What you need

| Item | Needed for | Notes |
|---|---|---|
| Python 3.10 or newer (3.13 was used) | everything | `python --version` to check. On Windows install from python.org and tick "Add to PATH". |
| Git Bash or PowerShell | the commands below | any shell works; the commands are given for PowerShell and bash. |
| About 3 GB of free disk | packages, models of the embedder | plus 1–6 GB per experiment's data folder |
| [Ollama](https://ollama.com) | re-running an experiment with the real model (steps 4–6) | not needed for the tests, the demo, the dashboard or the replay of the recorded results |
| An NVIDIA GPU with 4 GB or more | optional | everything runs on CPU, only slower (the recorded runs used an RTX 2050 with 4 GB) |
| Node.js 18+ | optional: only to change the dashboard's front-end | the built dashboard is already inside the Python package |

---

## 1. Unpack and create the environment

Unzip the folder you were given. It contains two folders:

```text
ragspector-2/     the code, notebooks, tests and the recorded results (this is the repository)
context/          the report, synopsis, proposal, slides and the two papers (Word and PDF)
```

Open a terminal **inside `ragspector-2/`** and create a virtual environment:

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if this is blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
python -m pip install --upgrade pip
pip install -r requirements.txt       # core + notebooks + dashboard (about 2 minutes)
pip install -e .                      # installs the `ragspector` command
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

Check that it works:

```bash
ragspector --help
```

---

## 2. Run the tests and the one-minute demo (no model, no key)

```bash
pytest                      # 257 tests, about one minute. All must pass.
ragspector demo             # a complete audit on a synthetic corpus with a mock generator
```

`ragspector demo` builds a small fictional corpus, a benchmark and a probe pool, runs every probe three
times against a deterministic mock target, compares the selection policies over 30 seeds, runs one adaptive
audit and prints its Reliability Card. It writes to `data/mock/`. It is a demonstration of the machinery,
not a result: every file it writes says so.

The same thing as a notebook: open `notebooks/00_quickstart_mock.ipynb` in Jupyter
(`pip install jupyterlab`, then `jupyter lab`) and run all cells.

---

## 3. Look at the recorded results (no model, no key)

The finished experiments are in `results/`:

```text
results/wikipedia/           the Wikipedia run (17 questions, 270 probes)
results/hotpotqa/            the HotpotQA run (500 questions, 3,563 probes)
results/hotpotqa_first_run/  a compact record of the earlier 100-question HotpotQA pilot
```

Three ways to read them:

1. **Reliability Card.** Open `results/<run>/reports/reliability_card.html` in a browser (double-click). One
   self-contained file with the summary, every test, every confirmed failure and its evidence, the H1
   comparison and the run history.
2. **Dashboard.**
   ```bash
   ragspector serve --data-dir results
   ```
   then open <http://127.0.0.1:8000>. All tabs work from the saved files; audits can be re-run as free
   replays. API documentation is at `/docs`. Stop it with Ctrl+C.
3. **Files.** `RESULTS.md` explains every number and links to the file it comes from. The raw evidence is
   `results/<run>/cache/responses.jsonl` (every model answer), `results/<run>/results/outcome_table_v1.jsonl`
   (every probe verdict), `results/<run>/results/REVIEW_LOG.md` (the manual review decisions, HotpotQA) and
   `results/<run>/benchmark/` (the questions and expected answers).

### 3.1 Reproduce the statistics without the model

The policy comparison, the weight tuning and the card are **replays** of the recorded outcome table. They
need no model and no search index, but they rewrite files, so work on a copy:

```powershell
Copy-Item -Recurse results\hotpotqa replay_hotpotqa
$env:RAGSPECTOR_NO_DOTENV = "1"                 # do not read .env
$env:RAGSPECTOR_DATA_DIR = "replay_hotpotqa"
python -c "from ragspector.nbtools import open_pipeline; p = open_pipeline('configs/hotpotqa.toml'); p.compare_policies(); p.tune_and_compare(); p.build_card()"
```

(bash: `export RAGSPECTOR_NO_DOTENV=1 RAGSPECTOR_DATA_DIR=replay_hotpotqa`.) The outputs appear in
`replay_hotpotqa/experiments/` and `replay_hotpotqa/reports/` and match `results/hotpotqa/`.

The pre-registered confirmation analysis (questions 101–500 with frozen weights) is one command:

```bash
python scripts/confirm_analysis.py replay_hotpotqa
```

It prints the decisions for claims C1–C5 of `CONFIRMATION_PROTOCOL.md` and writes
`replay_hotpotqa/experiments/confirmation.json`. It takes about 15 minutes (30 seeds × 4 budgets × 12
policies, 10,000 bootstrap resamples).

---

## 4. Install the models for a real run

Everything from here on re-runs an experiment against a real language model. The recorded runs used two
models on a local Ollama server; both are free downloads.

1. Install Ollama from <https://ollama.com> and start it.
2. Set the environment variable `OLLAMA_CONTEXT_LENGTH=8192` **before** Ollama starts (Windows: Settings →
   System → Advanced system settings → Environment Variables → New user variable; then quit Ollama from the
   tray and start it again). Without it a long prompt is silently cut off at the start.
3. Pull the models (about 2 GB and 5 GB):
   ```bash
   ollama pull llama3.2:3b     # the system under test
   ollama pull qwen3:8b        # writes the Wikipedia questions and the paraphrased probes
   ```
4. Check: `ollama list` shows both; `ollama run llama3.2:3b "Say hello"` answers.

Install the extra Python packages for real embeddings and datasets:

```bash
pip install -r requirements-rag.txt     # sentence-transformers, chromadb, datasets (several minutes)
```

`pip install sentence-transformers` installs the CPU build of PyTorch. For an NVIDIA GPU, install the CUDA
build from <https://pytorch.org/get-started/locally/> first; the code picks CUDA automatically
(`device = "auto"` in the config).

---

## 5. Configure `.env`

```powershell
Copy-Item .env.example .env       # bash: cp .env.example .env
```

The defaults in `.env.example` are exactly the setup of the recorded runs (both models on
`http://localhost:11434/v1`, no key). Open `.env` in a text editor only if you want to change something:

| Variable | Meaning |
|---|---|
| `RAGSPECTOR_TARGET_BASE_URL`, `_API_KEY`, `_MODEL` | the system under test. Any OpenAI-compatible endpoint works (Ollama, vLLM, OpenRouter). |
| `RAGSPECTOR_JUDGE_BASE_URL`, `_API_KEY`, `_MODEL` | the second model that writes questions and paraphrases. Keep it different from the target. |
| `RAGSPECTOR_DATA_ROOT` | where the run data goes. **Keep it outside OneDrive / Dropbox** (the index and the cache are rewritten often), for example `C:/ragspector-data`. |
| `HF_TOKEN` | optional Hugging Face token for faster dataset downloads. |

`.env` is git-ignored. Never paste a key into a notebook or a config file.

---

## 6. Run an experiment

### 6.1 The simple way: one command, unattended and resumable

```bash
python scripts/run_notebooks.py --config configs/hotpotqa.toml  --data-root C:/ragspector-data
python scripts/run_notebooks.py --config configs/wikipedia.toml --data-root C:/ragspector-data
```

The script runs notebooks 01 → 06 one after another on **copies** of the notebooks (so the committed
notebooks keep their saved outputs), starts Ollama if it is not running, logs to
`<data-root>/<name>_log.txt` and records finished notebooks in `<data-root>/<name>_state.json`.

If anything stops (a crash, a reboot, a closed laptop lid) **run the same command again**: finished
notebooks are skipped and the pipeline resumes inside the stage, because every answer is cached and every
finished probe is saved at once. Nothing is paid or computed twice.

Useful options:

```bash
--from 02 --to 04          # only some stages
--notebooks 05 06          # exactly these (the replay stages, no model needed)
--force                    # re-run a stage that is marked done
```

Only one run at a time: a `RUN.lock` file in the data root stops a second copy from starting.

### 6.2 Stage by stage (what happens and how long it takes)

| Notebook | What it does | Model | HotpotQA | Wikipedia |
|---|---|---|---|---|
| 01 knowledge base | download the data, chunk, embed, build the exact search index | no | 2 min | 45 min (10,000 articles, CPU) |
| 02 benchmark + baseline | build or write the questions, verify gold passages, answer every question unmodified | yes | 70 min for 500 questions | 15–30 min |
| 03 probes | generate candidates in five families, validate, screen, freeze the pool | paraphrases only | 75 min | 5 min |
| 04 outcome table | execute every applicable probe three times, evaluate, certify | yes | **8 hours** (3,563 probes) | 1–2 hours (270 probes) |
| 05 policy comparison | replay fixed / random / uniform / adaptive / Thompson over 30 seeds and 4 budgets; tune the weights; decide H1 | no | 6 min | 1 min |
| 06 audit + card | one adaptive audit, the Reliability Card, the results bundle | no | 1 min | 1 min |
| 07 judge validation | measure the lexical judge on 299 RAGTruth responses | no | 5 min | 5 min |

Times are from an RTX 2050 laptop with 4 GB of GPU memory. On CPU only, multiply the model stages by about 4.

To run the notebooks by hand instead, start `jupyter lab`, open `notebooks/01_…` and set the two
environment variables first (`RAGSPECTOR_CONFIG=configs/hotpotqa.toml`, `RAGSPECTOR_DATA_ROOT=…`), or set
`CONFIG` in the first cell. The same stages exist on the command line:
`ragspector run --config configs/hotpotqa.toml` or `ragspector stage kb|benchmark|baselines|probes|outcomes|compare|audit|card --config …`.

### 6.3 The manual review step (HotpotQA, after notebook 04)

The certification rule needs a human for failures that only the heuristic judge supports. Notebook 04
prints how many there are ("N judge-only failures await confirmation"). To review them:

```python
import os; os.environ["RAGSPECTOR_CONFIG"] = "configs/hotpotqa.toml"; os.environ["RAGSPECTOR_DATA_ROOT"] = "C:/ragspector-data"
from ragspector.nbtools import open_pipeline
pipe = open_pipeline()
pipe.confirm_failures(["probe_…", "probe_…"])     # real failures
pipe.reject_failures(["probe_…"])                  # false alarms (recorded as passes)
```

Decisions are stored in `results/human_confirmed_failures.json` and `results/human_rejected_failures.json`
and the outcome table is re-certified. Write the reason for every decision down, as `results/REVIEW_LOG.md`
does for the recorded run. Then run notebooks 05 and 06 again (`--notebooks 05 06 --force`).

### 6.4 Publish a finished run into `results/`

```bash
python scripts/export_results.py --data-root C:/ragspector-data --runs hotpotqa
```

It copies everything except the search index and the raw article dump, and refuses to copy a file that
looks like it contains an API key.

---

## 7. Where things are

```text
ragspector-2/
├── src/ragspector/          the package: kb/ rag/ benchmark/ probes/ evaluation/ selection/ audit/
│                            experiments/ reporting/ api/   (see README.md, "Components")
├── notebooks/               00–07 with outputs (Wikipedia run); hotpotqa_run/ = the executed HotpotQA copies
├── configs/                 mock.toml · wikipedia.toml · hotpotqa.toml
├── scripts/                 run_notebooks.py (driver) · run_notebook.py · export_results.py ·
│                            confirm_analysis.py · build_notebooks.py (regenerates the notebooks)
├── tests/                   257 pytest tests
├── results/                 the recorded runs (see section 3)
├── frontend/                dashboard source (React + Vite + TypeScript); built copy ships in the package
├── README.md                technical overview of the system
├── RESULTS.md               the results, every number linked to its file
├── CONFIRMATION_PROTOCOL.md the pre-registered protocol of the HotpotQA confirmation run
├── bunny.md                 the complete plain-language guide
└── HOW_TO_RUN.md            this file
```

---

## 8. Common problems

| Symptom | Cause and fix |
|---|---|
| `ragspector` is not recognised | the virtual environment is not active, or `pip install -e .` was skipped. Activate it (`.\.venv\Scripts\Activate.ps1`) and install again. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `cmd` with `.venv\Scripts\activate.bat`. |
| Notebook 02 stops with "model check failed" | Ollama is not running (`ollama serve`), the model is not pulled, or `.env` points elsewhere. The check is one request per model and stops with a readable message. |
| Answers are cut off or the model "forgets" the passages | `OLLAMA_CONTEXT_LENGTH=8192` was not set before Ollama started. Set it, restart Ollama, delete nothing: the run resumes and re-asks only what failed. |
| `CUDA out of memory` or the GPU is not used | only one model fits in 4 GB at a time; Ollama swaps them. For the embedder, `device = "cpu"` in the config is always safe. |
| `PermissionError` while writing | the data folder is inside OneDrive and the sync client has a file open. Use a folder outside OneDrive (`RAGSPECTOR_DATA_ROOT`) or pause syncing. |
| "the pipeline refuses to open a directory that another configuration built" | `RAGSPECTOR_DATA_DIR` points one configuration at another one's folder. Use `RAGSPECTOR_DATA_ROOT` (one sub-folder per configuration) instead. |
| `UnicodeDecodeError` on Windows when reading a result file in your own script | open files with `encoding="utf-8"`, or set `PYTHONUTF8=1`. The project's own code always does. |
| The daily API limit of a hosted model is hit | the stage stops with `LLMQuotaError`; progress is saved. Run the same command again after the reset. |
| Tests fail after you changed `src/` | run `pytest -x` to see the first failure; the tests pin the formulas to the report's reference numbers. |

---

## 9. Rebuilding the documents (optional)

The papers and the aligned project documents are generated from scripts in `context/`:

- `context/paper/source/README.txt` explains how the research paper is built (Python for the figures,
  Node.js `docx` for the Word file, Word itself for the PDF).
- `context/paper/review/source/README.txt` does the same for the review paper.
- `context/_alignment_tools/` holds the scripts that updated the report, synopsis, proposal, slides and
  component definition with the final results.

For editing, use the `…_Editable.docx` files: they are ordinary Word documents, every letter can be changed.
