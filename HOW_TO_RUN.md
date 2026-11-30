# How to run RAGspector on your own computer

This is the setup guide for someone who has just received the project and wants to run it on their own laptop. Nothing here needs an API key or a paid service. The recorded experiments used a local [Ollama](https://ollama.com) server.

Do the steps in order. Stop at the end of section 5 if you only want to check that the project works and read the finished results. Sections 6 and 7 re-run an experiment with the real models and take many hours.

[README.md](README.md) explains what the project does. [RESULTS.md](RESULTS.md) explains every recorded number. This file only says how to run it.

---

## 1. Install these programs first

Install these before you clone the repository.

| Install | Required? | What to do |
|---|---|---|
| Python 3.10 or newer. Python 3.13 was used. | Yes | Download it from [python.org](https://www.python.org/downloads/). On Windows, tick **Add python.exe to PATH** on the first installer screen. Check with `python --version`. |
| Git | Yes | Download it from [git-scm.com](https://git-scm.com/downloads). Check with `git --version`. |
| About 3 GB of free disk | Yes, for the checks in sections 4 and 5 | The Python packages and the demo output. |
| About 15 GB more free disk | Only for a real re-run (section 7) | `llama3.2:3b` is about 2 GB, `qwen3:8b` is about 5.2 GB, and PyTorch plus the embedding model need several GB more. A new experiment then needs 1–6 GB for its data folder. |
| [Ollama](https://ollama.com) | Only for a real re-run (section 7) | Not needed for the tests, the demo, the dashboard, or a replay of the recorded results. |
| An NVIDIA GPU with 4 GB or more | No | Everything runs on the CPU. A real re-run is slower there. The recorded runs used an RTX 2050 with 4 GB. |
| Node.js 18 or newer | No | Only if you want to change the dashboard's React source. The built dashboard is already inside the Python package. |

On Windows, use PowerShell. The commands below are written for PowerShell. The bash versions are for Linux and macOS. PowerShell 5.1 does not accept `&&`; run one command, wait for it to finish, then run the next.

---

## 2. Get the code

```powershell
git clone https://github.com/Akshat-GD/RAGspector.git
cd RAGspector
```

Open a terminal **in the repository folder**, the folder that contains this file, `src`, `tests`, and `results`. After `git clone`, that folder is `RAGspector`. If you were given a zip instead, it is the inner folder named `ragspector-2`.

Until the pull request that brings the finished project onto `main` is accepted, `main` contains only an old README. If `src` and this file are missing after the clone, get the finished branch:

```powershell
git checkout ragspector-2-onto-main
```

After that pull request is merged, `main` itself is enough and the `git checkout` line is not needed.

---

## 3. Create the Python environment

Stay in the repository folder. Create the environment once:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` installs the packages for the tests, the demo, the notebooks, and the dashboard. `pip install -e .` installs the `ragspector` command.

Every new terminal must activate the environment again before the commands in the later sections:

```powershell
cd RAGspector
.\.venv\Scripts\Activate.ps1
```

If Windows refuses to run `Activate.ps1`, run this once and then try the activation again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

If activation is still blocked, you do not need it. Call the tools by their path inside `.venv` instead. On Windows that is `.\.venv\Scripts\python.exe` and `.\.venv\Scripts\ragspector.exe`. On Linux and macOS it is `.venv/bin/python` and `.venv/bin/ragspector`.

Check the command:

```powershell
ragspector --help
```

You should see the commands `demo`, `run`, `stage`, `card`, and `serve`.

Copy the environment file. The copy is git-ignored. The values already in `.env.example` are the local Ollama setup used for the recorded runs, and they need no API key. You can leave `.env` as copied for the tests and the demo.

```powershell
Copy-Item .env.example .env
```

```bash
cp .env.example .env
```

On Windows, set this once in the same terminal before Python commands so result files are read as UTF-8:

```powershell
$env:PYTHONUTF8 = "1"
```

---

## 4. Run the tests and the demo

These two commands do not need Ollama, a GPU, or an API key. They are the check that the project runs on this computer.

```powershell
$env:PYTHONUTF8 = "1"
$env:RAGSPECTOR_NO_DOTENV = "1"
pytest -q
ragspector demo
```

```bash
RAGSPECTOR_NO_DOTENV=1 pytest -q
ragspector demo
```

`pytest -q` runs 257 tests and takes about one minute. All of them must pass. `RAGSPECTOR_NO_DOTENV=1` tells the tests not to read `.env`.

`ragspector demo` takes a few minutes. It builds a small fictional corpus, a benchmark, and a probe pool, runs every probe three times against a deterministic mock generator, compares the selection policies over 30 seeds, runs one adaptive audit, and prints a Reliability Card. It writes that demonstration to `data/mock/`. The card says it is a synthetic demo. It is not a result about a real RAG system, and it does not change the recorded results in `results/`.

The same demo can be run as a notebook. Install Jupyter once with `pip install jupyterlab`, start it with `jupyter lab`, open `notebooks/00_quickstart_mock.ipynb`, and run all cells.

---

## 5. Read the recorded results

The finished experiments are already in the repository. Opening them does not need a model.

```text
results/wikipedia/           the Wikipedia run (17 questions, 270 probes)
results/hotpotqa/            the HotpotQA run (500 questions, 3,563 probes)
results/hotpotqa_first_run/  a compact record of the earlier 100-question HotpotQA pilot
```

Three ways to read them:

1. **Reliability Card.** In a file browser, open `results/hotpotqa/reports/reliability_card.html` or `results/wikipedia/reports/reliability_card.html`. Each file is self-contained: the summary, every test, every confirmed failure and its evidence, the H1 comparison, and the run history.
2. **Dashboard.** From the repository folder, with the virtual environment active:

   ```powershell
   ragspector serve --data-dir results
   ```

   Then open <http://127.0.0.1:8000> in a browser. Both runs appear in the list. API documentation is at <http://127.0.0.1:8000/docs>. Stop the server with Ctrl+C. Leave this running only while you are looking at the dashboard.
3. **Files.** `RESULTS.md` explains every number and names the file it comes from. The raw evidence for a run is `results/<run>/cache/responses.jsonl` (every model answer), `results/<run>/results/outcome_table_v1.jsonl` (every probe verdict), `results/hotpotqa/results/REVIEW_LOG.md` (the HotpotQA review decisions), and `results/<run>/benchmark/` (the questions and expected answers).

### 5.1 Reproduce the statistics without a model

The policy comparison, the weight tuning, and the Reliability Card are replays of the recorded outcome table. They need no model and no search index. They rewrite files, so work on a copy and do not edit `results/` itself:

```powershell
Copy-Item -Recurse results\hotpotqa replay_hotpotqa
$env:PYTHONUTF8 = "1"
$env:RAGSPECTOR_NO_DOTENV = "1"
$env:RAGSPECTOR_DATA_DIR = "replay_hotpotqa"
python -c "from ragspector.nbtools import open_pipeline; p = open_pipeline('configs/hotpotqa.toml'); p.compare_policies(); p.tune_and_compare(); p.build_card()"
```

```bash
cp -a results/hotpotqa replay_hotpotqa
export PYTHONUTF8=1 RAGSPECTOR_NO_DOTENV=1 RAGSPECTOR_DATA_DIR=replay_hotpotqa
python -c "from ragspector.nbtools import open_pipeline; p = open_pipeline('configs/hotpotqa.toml'); p.compare_policies(); p.tune_and_compare(); p.build_card()"
```

The new files appear in `replay_hotpotqa/experiments/` and `replay_hotpotqa/reports/`. They match `results/hotpotqa/`.

The pre-registered confirmation analysis, HotpotQA questions 101–500 with frozen weights, is one command and takes about 15 minutes:

```powershell
python scripts/confirm_analysis.py replay_hotpotqa
```

It prints the decisions for claims C1–C5 of `CONFIRMATION_PROTOCOL.md` and writes `replay_hotpotqa/experiments/confirmation.json`.

You can stop here. The sections below are only for generating a new experiment.

---

## 6. What a real re-run needs

A real re-run calls two local models. Install both, then install the extra Python packages, then point the data folder outside OneDrive or Dropbox.

### 6.1 Ollama and the two models

1. Install Ollama from <https://ollama.com>.
2. Set `OLLAMA_CONTEXT_LENGTH` to `8192` **before** Ollama starts. A smaller window silently cuts off the start of a long prompt. On Windows, in PowerShell:

   ```powershell
   [System.Environment]::SetEnvironmentVariable("OLLAMA_CONTEXT_LENGTH", "8192", "User")
   ```

   Quit Ollama from the system tray, close any `ollama serve` window, and start Ollama again so it reads the new value. On Linux or macOS, export the variable in the same shell that starts Ollama:

   ```bash
   export OLLAMA_CONTEXT_LENGTH=8192
   ollama serve
   ```

3. Download the two models the recorded runs used:

   ```powershell
   ollama pull llama3.2:3b
   ollama pull qwen3:8b
   ```

   `llama3.2:3b` is the system under test. `qwen3:8b` writes the Wikipedia questions and the paraphrased probes. Keep them different.

4. Check both models. `ollama list` must show `llama3.2:3b` and `qwen3:8b`. Then:

   ```powershell
   ollama run llama3.2:3b "Say hello"
   ```

   It should answer. Type `/bye` to leave the chat. Ollama must stay running while a real experiment is in progress. On this project only one model fits in 4 GB of GPU memory at a time; Ollama swaps them.

### 6.2 Extra Python packages

With the virtual environment active:

```powershell
pip install -r requirements-rag.txt
```

This installs sentence-transformers, ChromaDB, and Hugging Face `datasets`. It also installs the CPU build of PyTorch and takes several minutes. For an NVIDIA GPU, install the CUDA build of PyTorch from <https://pytorch.org/get-started/locally/> first. The project configs use `device = "auto"` and then use CUDA when it is available. `device = "cpu"` in the config is always safe.

### 6.3 The `.env` file

If you did not copy it in section 3, copy it now:

```powershell
Copy-Item .env.example .env
```

The defaults are the recorded setup. Change `.env` only if your models are somewhere else:

| Variable | Meaning |
|---|---|
| `RAGSPECTOR_TARGET_BASE_URL`, `RAGSPECTOR_TARGET_API_KEY`, `RAGSPECTOR_TARGET_MODEL` | The system under test. The default is `http://localhost:11434/v1`, key `ollama`, model `llama3.2:3b`. Any OpenAI-compatible server works. |
| `RAGSPECTOR_JUDGE_BASE_URL`, `RAGSPECTOR_JUDGE_API_KEY`, `RAGSPECTOR_JUDGE_MODEL` | The second model, which writes questions and paraphrases. The default is `qwen3:8b` on the same Ollama server. |
| `RAGSPECTOR_DATA_ROOT` | Where a new run writes its files. Keep this **outside OneDrive and Dropbox**, because the index and the cache are rewritten often. Remove the `#` and set for example `RAGSPECTOR_DATA_ROOT=C:/ragspector-data`. |
| `HF_TOKEN` | Optional Hugging Face token. It only speeds up dataset downloads. |

Never paste a key into a notebook, a config file, or a commit. `.env` is git-ignored.

---

## 7. Run a new experiment

Create the data folder first, outside OneDrive. On Windows:

```powershell
New-Item -ItemType Directory -Force C:\ragspector-data
```

Uncomment `RAGSPECTOR_DATA_ROOT` in `.env`, or pass `--data-root` as below. Only one experiment may run at a time. A `RUN.lock` file in the data root stops a second copy.

### 7.1 One command

With the virtual environment active and Ollama running:

```powershell
$env:PYTHONUTF8 = "1"
python scripts/run_notebooks.py --config configs/hotpotqa.toml --data-root C:/ragspector-data
```

The Wikipedia experiment is the same command with `configs/wikipedia.toml`.

The script runs notebooks 01 through 06 on copies of the notebooks, so the notebooks stored in the repository keep their saved outputs. It starts Ollama when Ollama is not already running. It writes a log at `C:/ragspector-data/<name>_log.txt` and records finished notebooks in `C:/ragspector-data/<name>_state.json`.

If the laptop sleeps, the process crashes, or you stop it, run the **same command** again. Finished notebooks are skipped. Inside a notebook, finished probes are already saved, and cached answers are not requested again.

Useful options:

```text
--from 02 --to 04          only these stages
--notebooks 05 06          only these notebooks; the replay stages need no model
--force                    re-run a stage that is already marked done
```

### 7.2 What each stage does, and how long it takes

| Notebook | What it does | Calls a model? | HotpotQA | Wikipedia |
|---|---|---|---|---|
| 01 knowledge base | Download the data, chunk it, embed it, and build the search index | No | 2 min | 45 min for 10,000 articles on CPU |
| 02 benchmark and baseline | Build or load the questions, check the gold passages, and answer every question with no intervention | Yes | 70 min for 500 questions | 15–30 min |
| 03 probes | Generate the five probe families, validate them, and freeze the pool | Paraphrases only | 75 min | 5 min |
| 04 outcome table | Run every applicable probe three times, score it, and certify it | Yes | **8 hours** (3,563 probes) | 1–2 hours (270 probes) |
| 05 policy comparison | Replay fixed, random, uniform, adaptive, and Thompson selection over 30 seeds and 4 budgets, tune the weights, and decide H1 | No | 6 min | 1 min |
| 06 audit and card | Run one adaptive audit and write the Reliability Card | No | 1 min | 1 min |
| 07 judge validation | Score the lexical judge on 299 RAGTruth responses | No | 5 min | 5 min |

These times are from an RTX 2050 laptop with 4 GB of GPU memory. On a CPU, multiply the model stages by about 4.

To run the notebooks yourself, start `jupyter lab`, set `RAGSPECTOR_CONFIG` and `RAGSPECTOR_DATA_ROOT` in the environment, and open `notebooks/01_build_knowledge_base.ipynb`. The same stages exist on the command line:

```powershell
ragspector run --config configs/hotpotqa.toml
ragspector stage kb --config configs/hotpotqa.toml
```

`stage` accepts `kb`, `benchmark`, `baselines`, `probes`, `outcomes`, `compare`, `audit`, and `card`.

### 7.3 Review the judge-only failures

After notebook 04, some failures are supported only by the heuristic judge. Those are not certified until a person confirms them. The notebook prints how many there are. In a Python session with the same environment variables:

```python
import os
os.environ["RAGSPECTOR_CONFIG"] = "configs/hotpotqa.toml"
os.environ["RAGSPECTOR_DATA_ROOT"] = "C:/ragspector-data"
from ragspector.nbtools import open_pipeline
pipe = open_pipeline()
pipe.confirm_failures(["probe_…"])    # a real failure
pipe.reject_failures(["probe_…"])     # a false alarm; recorded as a pass
```

Write the reason for every decision in a review log, as `results/hotpotqa/results/REVIEW_LOG.md` does for the recorded run. Then run notebooks 05 and 06 again:

```powershell
python scripts/run_notebooks.py --config configs/hotpotqa.toml --data-root C:/ragspector-data --notebooks 05 06 --force
```

### 7.4 Copy a finished run into `results/`

```powershell
python scripts/export_results.py --data-root C:/ragspector-data --runs hotpotqa
```

This copies the run into `results/hotpotqa`, except the search index and the raw article dump. It refuses to copy a file that looks like it contains an API key. Do not edit the recorded files in `results/` by hand.

---

## 8. Where the files are

```text
RAGspector/
├── src/ragspector/          the package
├── notebooks/               notebooks 00–07; hotpotqa_run/ holds the executed HotpotQA copies
├── configs/                 mock.toml, wikipedia.toml, hotpotqa.toml
├── scripts/                 run_notebooks.py, confirm_analysis.py, export_results.py
├── tests/                   257 pytest tests
├── results/                 the recorded Wikipedia and HotpotQA runs
├── frontend/                dashboard source; the built copy is already in the package
├── README.md                what the system is
├── RESULTS.md               the recorded numbers
├── CONFIRMATION_PROTOCOL.md the pre-registered HotpotQA confirmation
└── HOW_TO_RUN.md            this file
```

The report, synopsis, proposal, slides, and papers are not in this repository.

---

## 9. If something fails

| What you see | What to do |
|---|---|
| `python` is not recognised | Reinstall Python from python.org and tick **Add python.exe to PATH**. Close the terminal and open a new one. |
| `ragspector` is not recognised | The virtual environment is not active, or `pip install -e .` was skipped. Activate `.venv` and run `pip install -e .` again. |
| `Activate.ps1 cannot be loaded because running scripts is disabled` | Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or call `.\.venv\Scripts\ragspector.exe` directly. |
| `pytest` is not recognised | Activate `.venv`, then run `python -m pytest -q`. |
| Notebook 02 stops with "model check failed" | Ollama is not running, the model was not pulled, or `.env` points at a different server. Start Ollama, run `ollama list`, and check the three `RAGSPECTOR_TARGET_*` and three `RAGSPECTOR_JUDGE_*` lines in `.env`. |
| Answers are cut off, or the model ignores the passages | `OLLAMA_CONTEXT_LENGTH=8192` was not set before Ollama started. Set it, quit Ollama, start Ollama again, and run the same experiment command. Cached answers are kept. |
| `CUDA out of memory` | Only one model fits in 4 GB at a time. Close any other model. For the embedder, set `device = "cpu"` in the config. |
| `PermissionError` while writing | The data folder is inside OneDrive or Dropbox. Set `RAGSPECTOR_DATA_ROOT` to a folder outside it, such as `C:/ragspector-data`. |
| The pipeline refuses a directory built by another configuration | `RAGSPECTOR_DATA_DIR` is pointing one experiment at another experiment's folder. Use `RAGSPECTOR_DATA_ROOT` instead. Each configuration then gets its own subfolder. |
| `UnicodeDecodeError` on Windows | Set `$env:PYTHONUTF8 = "1"` before the command. |
| A hosted model reports a daily limit | The stage stops with `LLMQuotaError` and keeps its progress. Run the same command again after the limit resets. The local Ollama setup in `.env.example` has no daily limit. |
| A test fails after you change `src/` | Run `pytest -x` to see the first failure. The tests pin the formulas to the numbers in the report. |
