# Visual RAG: local setup guide

How to install and run the Visual RAG question system on a single machine (a lab PC, a laptop or an on-premise server). Everything runs locally except the optional LLM, which is reached through OpenRouter.

The steps were tested on macOS (Apple Silicon) with Python 3.12, PostgreSQL 16.15 and pgvector 0.8.6. Linux and Windows commands are given where they differ.

---

## Contents

1. [What you need](#1-what-you-need)
2. [Get the code](#2-get-the-code)
3. [Set up PostgreSQL with pgvector](#3-set-up-postgresql-with-pgvector)
4. [Create the Python environment](#4-create-the-python-environment)
5. [Configure `.env`](#5-configure-env)
6. [Load the question bank](#6-load-the-question-bank)
7. [Create examiner accounts](#7-create-examiner-accounts)
8. [Start the system](#8-start-the-system)
9. [Check that it works](#9-check-that-it-works)
10. [Day-to-day use](#10-day-to-day-use)
11. [Moving an existing installation to another machine](#11-moving-an-existing-installation-to-another-machine)
12. [Machines without internet](#12-machines-without-internet)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. What you need

| Item | Requirement | Notes |
|---|---|---|
| Python | **3.12** | The pinned packages were built and tested on 3.12. 3.11 also works. |
| PostgreSQL | **16** with the **pgvector** extension (0.8.x) | Docker is the easiest way to get both. |
| RAM | 16 GB recommended | Three models stay in memory while the server runs. |
| Disk | About 12 GB free | Models are about 7.7 GB, Python packages about 3 GB, the code and data under 50 MB. |
| Internet | On first run | Downloads Python packages and the three models from Hugging Face. See [section 12](#12-machines-without-internet) for offline machines. |
| GPU | Not needed | The models run on CPU (or Apple MPS on a Mac). |
| OpenRouter API key | Optional | Needed only for **Ask** and LLM-assisted **Generate**. Without it, search, PDF export and the built-in question sampler still work. |

> **Do not put the project inside a cloud-synced folder** (iCloud Desktop/Documents, OneDrive, Dropbox) on a machine that is low on disk space. The sync client can replace files with cloud-only placeholders, and the server then hangs at startup without any error. See [Troubleshooting: server hangs at startup](#server-hangs-at-startup-with-no-output).

---

## 2. Get the code

```bash
git clone https://github.com/Lakshay932/DRDO_VisualRag.git
cd DRDO_VisualRag
```

The repository already contains the question bank (`data/`), the cached embeddings (`visual_rag/data/embeddings/`) and the database schema, so nothing has to be generated from scratch.

All later commands are run from the `visual_rag/` folder unless stated otherwise:

```bash
cd visual_rag
```

---

## 3. Set up PostgreSQL with pgvector

Pick **one** option.

### Option A: Docker (recommended, any operating system)

Install Docker Desktop (macOS or Windows) or Docker Engine (Linux) and make sure it is running. Then:

```bash
docker compose -f db/docker-compose.yml up -d
```

This starts PostgreSQL 16 with pgvector on `127.0.0.1:5432` with:

| Setting | Value |
|---|---|
| database | `visual_rag` |
| user | `visual_rag` |
| password | `visual_rag` |

Create the tables:

```bash
docker compose -f db/docker-compose.yml exec -T db psql -U visual_rag -d visual_rag < db/schema.sql
```

Your connection string (used in step 5) is:

```
host=127.0.0.1 port=5432 dbname=visual_rag user=visual_rag password=visual_rag
```

> If PostgreSQL is already installed and running natively on the same machine, it already holds port 5432 and the container cannot start. Either stop the native server, or change the port mapping in `db/docker-compose.yml` to `"127.0.0.1:5433:5432"` and use `port=5433` in the connection string.

### Option B: native install on macOS (Homebrew)

```bash
brew install postgresql@16
brew services start postgresql@16
brew install pgvector
createdb visual_rag
psql -d visual_rag -f db/schema.sql
```

If `psql` reports that the `vector` extension is not available, the Homebrew pgvector build targets a different PostgreSQL version. Build it for version 16 from source:

```bash
git clone --branch v0.8.6 https://github.com/pgvector/pgvector.git /tmp/pgvector
cd /tmp/pgvector
export PG_CONFIG=$(brew --prefix postgresql@16)/bin/pg_config
make && make install
cd -
psql -d visual_rag -f db/schema.sql
```

Connection string: `dbname=visual_rag` (this is the default, so step 5 needs no change).

### Option C: native install on Ubuntu / Debian

```bash
# PostgreSQL's own apt repository provides version 16 and pgvector
sudo apt install -y postgresql-common
sudo /usr/share/postgresql-common/pgdg/apt.postgresql.org.sh
sudo apt install -y postgresql-16 postgresql-16-pgvector

sudo -u postgres createuser --superuser "$USER"
createdb visual_rag
psql -d visual_rag -f db/schema.sql
```

Connection string: `dbname=visual_rag`.

### Option D: Windows

Use **Option A (Docker Desktop)**. Building pgvector natively on Windows needs Visual Studio build tools and is not worth the effort for this project.

---

## 4. Create the Python environment

**macOS / Linux**

```bash
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\pip install --upgrade pip
.venv\Scripts\pip install -r requirements.txt
```

The install downloads about 3 GB (mostly PyTorch) and takes 5 to 15 minutes.

Check it:

```bash
.venv/bin/python -c "import torch, sentence_transformers, open_clip, fastapi, psycopg, shapely; print('OK', torch.__version__)"
```

> On Windows, replace `.venv/bin/` with `.venv\Scripts\` in every command in this guide.

> If the project folder is inside a cloud-synced folder, you can create the environment somewhere else instead, for example `python3.12 -m venv ~/.venvs/visual_rag`, and use `~/.venvs/visual_rag/bin/` in place of `.venv/bin/`.

---

## 5. Configure `.env`

```bash
cp .env.example .env          # Windows: copy .env.example .env
```

Open `visual_rag/.env` and set:

| Variable | Value |
|---|---|
| `VISUAL_RAG_DSN` | The connection string from step 3. |
| `VISUAL_RAG_OPENROUTER_API_KEY` | Your key from https://openrouter.ai (optional). |
| `VISUAL_RAG_OPENROUTER_MODEL` | Any OpenRouter model id, e.g. `nvidia/nemotron-3-ultra-550b-a55b:free` (optional). |
| `VISUAL_RAG_API_URL` | Leave as `http://localhost:8000`. |

`.env` is git-ignored. Never commit it.

---

## 6. Load the question bank

```bash
.venv/bin/python rag/normalize.py     # data/records → data/corpus.jsonl
.venv/bin/python rag/embed.py         # embeds only records that are not cached yet
.venv/bin/python db/load.py           # writes questions and vectors into PostgreSQL
```

Because the embeddings are already cached in the repository, `embed.py` should report nothing (or very little) to embed, and the whole step takes under a minute.

Check the result:

```bash
psql "<your connection string>" -c "SELECT family, count(*) FROM questions GROUP BY family;"
```

You should see about 1,468 questions across `fold_punch`, `mirror_water` and `rotation_series`.

---

## 7. Create examiner accounts

```bash
.venv/bin/python -m rag.users add examiner1 '<password>' "Examiner 1"
.venv/bin/python -m rag.users add examiner2 '<password>' "Examiner 2"
.venv/bin/python -m rag.users list
```

Passwords are stored as salted scrypt hashes in the database. Running `add` again for an existing username changes its password.

---

## 8. Start the system

```bash
.venv/bin/uvicorn rag.api:app --host 127.0.0.1 --port 8000
```

The first start downloads the three models (about 7.7 GB) into the Hugging Face cache (`~/.cache/huggingface`), which can take 10 to 30 minutes. Later starts take about 30 seconds. The server is ready when the log shows:

```
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

Open:

| Page | Address |
|---|---|
| Web application (sign in here) | http://127.0.0.1:8000/index.html |
| Interactive API documentation | http://127.0.0.1:8000/docs |

Optional engineering inspector (a second terminal):

```bash
.venv/bin/streamlit run ui/app.py      # http://127.0.0.1:8501
```

---

## 9. Check that it works

Quick check (with the server running):

```bash
curl http://127.0.0.1:8000/health
# {"db_ok":true,"models_loaded":true}
```

Full system test (a second terminal, server running):

```bash
.venv/bin/python eval/system_test.py --skip-llm --user examiner1 --password '<password>'
```

Drop `--skip-llm` to include live LLM generation (needs the OpenRouter key; live generation adds questions to the bank). Results are written to `data/evaluation/system_test.json`.

---

## 10. Day-to-day use

| Task | Command |
|---|---|
| Start the database (Docker) | `docker compose -f db/docker-compose.yml up -d` |
| Start the database (Homebrew) | `brew services start postgresql@16` |
| Start the server | `.venv/bin/uvicorn rag.api:app --host 127.0.0.1 --port 8000` |
| Stop the server | `Ctrl + C` in its terminal |
| Stop the database (Docker) | `docker compose -f db/docker-compose.yml down` (data is kept in the `pgdata` volume) |
| Get the latest code | `git pull`, then repeat step 6 |
| Back up the database | `pg_dump "<connection string>" > visual_rag_backup.sql` |

**Letting other computers on the same network use it**

```bash
.venv/bin/uvicorn rag.api:app --host 0.0.0.0 --port 8000
```

Others then open `http://<this-machine's-IP>:8000/index.html`. Find the IP with `ipconfig getifaddr en0` (macOS), `hostname -I` (Linux) or `ipconfig` (Windows). The firewall must allow incoming connections on port 8000. Sign-in traffic is not encrypted on plain HTTP, so only do this on a trusted network.

**Things to know**

- Sign-in sessions are kept in the server's memory. Restarting the server signs everyone out. Run a single server process (do not add `--workers`).
- Questions generated through the website are written to `data/records/` and `data/images/` and added to the database. Back up both the database and `data/`.

---

## 11. Moving an existing installation to another machine

The examiner accounts and each examiner's generation history live only in the database, not in git. To keep them:

```bash
# on the old machine
pg_dump "<old connection string>" > visual_rag_backup.sql

# copy visual_rag_backup.sql and the data/ folder to the new machine, then:
psql "<new connection string>" -f visual_rag_backup.sql
```

Skip steps 6 and 7 on the new machine when you restore a backup.

---

## 12. Machines without internet

Prepare on a machine that has internet, then copy across:

1. **Python packages**
   ```bash
   pip download -r requirements.txt -d wheels/      # on the connected machine, same OS and Python version
   pip install --no-index --find-links wheels/ -r requirements.txt   # on the offline machine
   ```
2. **Models**: copy the whole `~/.cache/huggingface` folder (`%USERPROFILE%\.cache\huggingface` on Windows), then on the offline machine set:
   ```bash
   export HF_HUB_OFFLINE=1        # Windows PowerShell: $env:HF_HUB_OFFLINE = "1"
   ```
3. **Docker image** (if using Docker): `docker save pgvector/pgvector:pg16 -o pgvector.tar`, then `docker load -i pgvector.tar`.

Without internet, Ask and LLM-assisted generation cannot reach OpenRouter. Search, PDF export and the deterministic generator still work. A locally hosted LLM can be used instead, since the LLM only proposes question parameters.

---

## 13. Troubleshooting

### Database

| Error message | Cause | Fix |
|---|---|---|
| `connection failed: ... Connection refused` | PostgreSQL is not running, or is on another port. | Start it (`docker compose -f db/docker-compose.yml up -d` or `brew services start postgresql@16`), and check the port in `VISUAL_RAG_DSN`. |
| `FATAL: database "visual_rag" does not exist` | The database was never created. | `createdb visual_rag`, then `psql -d visual_rag -f db/schema.sql`. |
| `FATAL: role "visual_rag" does not exist` | You are using the Docker connection string, but port 5432 is answered by a **native** PostgreSQL, not the container. | Stop the native server, or move the container to port 5433 (see Option A). |
| `FATAL: password authentication failed for user "visual_rag"` | The password in `VISUAL_RAG_DSN` does not match the database. | Use the password from `db/docker-compose.yml`. If you changed it after the first start, the old one is still stored in the `pgdata` volume. Either use the old password, or reset with `docker compose -f db/docker-compose.yml down -v`, which **deletes the database**. |
| `extension "vector" is not available` or `could not open extension control file ".../vector.control"` | pgvector is not installed for this PostgreSQL version. | Use the Docker image, install `postgresql-16-pgvector` (Ubuntu), or build pgvector from source (Option B). |
| `type "vector" does not exist` | `db/schema.sql` was not run, so the extension was never enabled. | `psql -d visual_rag -f db/schema.sql`. |
| `relation "questions" does not exist` | The tables were not created. | Run `db/schema.sql`, then step 6. |
| Search returns no results | The database is empty. | Run step 6 and check the count. |
| `Cannot connect to the Docker daemon` / `docker: command not found` | Docker is not installed or not running. | Start Docker Desktop and wait until it says it is running. |
| `Bind for 127.0.0.1:5432 failed: port is already allocated` | Another PostgreSQL holds port 5432. | As for `role "visual_rag" does not exist` above. |

### Python environment

| Error message | Cause | Fix |
|---|---|---|
| `python3.12: command not found` / `py: No suitable Python runtime found` | Python 3.12 is not installed. | macOS: `brew install python@3.12`. Ubuntu: `sudo apt install python3.12 python3.12-venv`. Windows: install from python.org. |
| `ERROR: No matching distribution found for torch==...` | The Python version or platform has no wheel for the pinned version (for example 32-bit Python, or a very new Python). | Use 64-bit Python 3.12. |
| `ModuleNotFoundError: No module named 'rag'` | The command was run from the wrong folder. | `cd visual_rag` first. Every command in this guide runs from there. |
| `ModuleNotFoundError: No module named 'torch'` (or any other package) | The system Python is being used instead of the virtual environment. | Use `.venv/bin/python`, `.venv/bin/uvicorn`, and so on, or activate the environment first with `source .venv/bin/activate`. |
| `error: externally-managed-environment` | `pip install` was run against the system Python. | Install into the virtual environment (step 4). |

### Server

| Symptom or error | Cause | Fix |
|---|---|---|
| `[Errno 48] Address already in use` (macOS) / `[Errno 98]` (Linux) / `[WinError 10048]` (Windows) | Port 8000 is taken, usually by an earlier server still running. | Stop it (macOS/Linux: `lsof -ti tcp:8000 \| xargs kill`), or use `--port 8001`. |
| The first start takes a long time | The models (about 7.7 GB) are downloading. | Wait. Progress shows in the terminal. Later starts take about 30 seconds. |
| `OSError: ... Can't load ... BAAI/bge-m3` / `LocalEntryNotFoundError` / connection timeout to huggingface.co | No internet during the first start, or a proxy is blocking Hugging Face. | Connect and retry, or copy the model cache (section 12). Behind a proxy, set `HTTPS_PROXY`. |
| `No space left on device` during the model download | Not enough disk. | Free about 10 GB, or point the cache elsewhere with `export HF_HOME=/path/with/space`. |
| The process is killed, or the machine freezes while loading | Not enough RAM. | Close other programs. 16 GB is recommended. |
| <a id="server-hangs-at-startup-with-no-output"></a>**The server hangs at startup with no output and almost no CPU** | The project is in a cloud-synced folder (for example the iCloud Desktop with "Optimize Mac Storage" on), and the sync client has replaced files with cloud-only placeholders. Reading one blocks until it downloads. | Move the project out of the synced folder (for example to `~/Projects/`), or keep the virtual environment outside it (step 4, last note). On macOS, `ls -lO <file>` shows `dataless` for an offloaded file, and `brctl download <file>` brings it back. |
| `/health` returns `"db_ok": false` | The server cannot reach the database. | Check that PostgreSQL is running and that `VISUAL_RAG_DSN` in `visual_rag/.env` is correct. |
| `.env` changes have no effect | The server reads `.env` only at startup, or the file is in the wrong folder. | It must be `visual_rag/.env`. Restart the server after editing it. |

### Web application

| Symptom or message | Cause | Fix |
|---|---|---|
| `wrong username or password` | The account does not exist, or the password is wrong. | `.venv/bin/python -m rag.users list` shows the accounts. `rag.users add <name> '<new password>'` resets a password. |
| `sign in first` after a server restart | Sessions are held in memory and were lost on restart. | Sign in again. |
| Ask answers `LLM not configured — set VISUAL_RAG_OPENROUTER_API_KEY ...` | The key or model is missing in `.env`. | Add both to `visual_rag/.env` and restart the server. |
| Ask or Generate fails with `401` | The OpenRouter key is invalid or revoked. | Create a new key on openrouter.ai. |
| Ask or Generate fails with `429` | The rate limit was hit (free models are limited). | Wait and retry, or choose a paid model. Generation falls back to the deterministic sampler when the LLM fails. |
| Question images are missing (broken image icons) | `data/images/` is missing or incomplete. | Make sure the full repository was cloned, or copy `data/` from the old machine. |
| Other computers cannot open the page | The server is bound to `127.0.0.1`, or a firewall is blocking it. | Start it with `--host 0.0.0.0` and allow port 8000 in the firewall. |
