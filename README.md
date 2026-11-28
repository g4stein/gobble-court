# 🦃⚖️ Gobble Court ft. The Stunt Turkey

**A federal tribunal for GitHub repos.** Untrusted code is detonated inside a disposable Fly.io Sprite, cross-examined by a dual-process AI court, and sentenced in a 1974 broadsheet with a wax-sealed PDF decree.

**Live:** https://gobble-clerk-b62cg.sprites.app · *Fly.io Hacksgiving 2026*

| 💵 **$0.00** runtime cost | 🛰️ **2-Sprite** architecture | ✅ **123** passing pytest tests | 📰 **Zero-build** 1974 Broadsheet UI |
|:---:|:---:|:---:|:---:|
| Local LLM + `:free` models + hard daily caps | Clerk holds connectors; Stunt holds nothing | `pytest -q` | Plain HTML/CSS/JS, no bundler |

---

## Architecture

```
                       Browser  (web/index.html · app.js · styles.css)
                          │   HTTPS + SSE  /api/cases/{id}/stream
                          ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ SPRITE: gobble-clerk                         FastAPI · court.main · :8080│
│                                                                          │
│  Sprite Services (persistent)                                            │
│   ├─ ollama        gemma3:1b  @ localhost:11434   (rubric tags, embeds)  │
│   └─ gobble-court  uvicorn court.main:app                                │
│                                                                          │
│  CourtWorker  single-lane FIFO · per-case event log · SSE pub/sub        │
│  System-1     deterministic noisy-OR gate ─► AUTO_CLEAR│ESCALATE│HARD_STOP│
│  System-2     prosecution · defense · judge · Weird Uncle (Pydantic-     │
│               validated, exhibit-ID grounded)                            │
│  data/hud.db  SQLite telemetry HUD + atomic $0 budget counters           │
│  data/archive/  Markdown dossiers + PDF decrees  ─► GET /archive/{file}  │
│                                                                          │
│  Fly.io Sprites Connectors (zero secrets in code; gateway injects creds) │
│   ├─ github      repo metadata, optional archive action                  │
│   ├─ apify       google-search-scraper evidence                          │
│   ├─ pinecone    case-law precedent (namespace "case-law")               │
│   └─ openrouter  openrouter/free  (System-2 synthesis)                   │
│                                                                          │
│  SPRITES_API_TOKEN  server-only env var, never in Git. Fly's Custom API  │
│  gateway refuses to proxy to api.sprites.dev itself, so the sprites_api  │
│  connector calls https://api.sprites.dev directly with this token.       │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │ api.sprites.dev  v1/sprites/gobble-stunt/
                                │   checkpoint · exec · checkpoints/{id}/restore
                                ▼
┌──────────────────────────────────────────────────────────────────────────┐
│ SPRITE: gobble-stunt                    "The Stunt Turkey" · Detonation  │
│                                          ZERO connectors · ZERO secrets  │
│                                                                          │
│  A. checkpoint ◄── created remotely before every run (no checkpoint →    │
│                    no detonation)                                        │
│  B. git clone untrusted repo                                             │
│     static scan: package.json / setup.py lifecycle scripts, TODO shame   │
│     touch /tmp/.gobble_marker                                            │
│     strace -f -e trace=connect -o /tmp/trace.log  <npm|pip install>      │
│     find / -xdev -newer /tmp/.gobble_marker   (stray writes)             │
│  C. finally: restore checkpoint  ◄── unconditional, asyncio.shield'ed    │
│     …and restored again when an Appeal is filed                          │
└──────────────────────────────────────────────────────────────────────────┘
```

The clerk never runs untrusted code and never restores its own checkpoint. All remote work goes through `court/checkpoints.py`.

---

## Features

### 🧨 Stunt Turkey Detonation Chamber (`court/detonate.py`, `court/checkpoints.py`)
- **Egress parsing:** `parse_strace_connects()` extracts every non-loopback IPv4/IPv6 `connect()` from the `strace -f` log. If `strace` is unavailable the run is honestly marked `trace_mode="logs_only"`.
- **Stray write detection:** a marker file is touched before install; `find / -xdev -newer` lists files written outside the trial directory.
- **Lifecycle script scanning:** `preinstall` / `install` / `postinstall` / `prepare` in `package.json`, plus `setup.py` hooks.
- **Checkpoint/restore lifecycle:** checkpoint → clone → detonate → restore in `finally`. One detonation at a time, because a restore resets the whole Sprite.

### 🧠 Dual-Process Cognitive Engine
- **System-1 (`court/system1.py`):** deterministic weighted noisy-OR over six signals: `egress_risk` 0.60, `lifecycle_script_risk` 0.50, `cve_evidence_risk` 0.45, `typosquat_risk` 0.45 (OSA edit distance against popular packages), `days_idle_norm` 0.35, `todo_shame_norm` 0.10.
  - `< 0.25` → `AUTO_CLEAR` · `0.25–0.72` → `ESCALATE` · `> 0.72` → `HARD_STOP`
- **Local rubric tagging (`court/brain.py`):** Ollama `gemma3:1b` with a JSON schema whose `exhibit_refs` is an `enum` of real exhibit IDs, so even a 1B model can't cite a missing exhibit.
- **System-2 synthesis:** OpenRouter `openrouter/free` writes the prosecution, defense, and judge output. `court/uncle.py` adds a two-sentence Weird Uncle remark tied to one real exhibit.
- **Grounding:** the Pydantic `Verdict` / `JudgeOutput` models reject unknown exhibit refs. The text checker rejects any cited exhibit or precedent ID not in the dossier. Failures get one retry, then a grounded template fallback.
- **Evidence:** Apify Google Search exhibits (`court/evidence.py`) and Pinecone precedent with Ollama-embedding fallback (`court/precedent.py`). Any connector failure yields no evidence and the trial continues.

### 📰 1974 Federal Supreme Court Broadsheet × Forensics Lab UI (`web/`)
- **Procedural woodcut turkey mugshots:** seeded SVG with crime accessories (bandit mask, monocle, biohazard, laurel, cobweb, ROASTED stamp) at `GET /api/cases/{id}/mugshot.svg`, served with a locked-down CSP.
- **Analog System-1 risk gauge** with a needle and the route label.
- **Clickable exhibit chips** that jump to the cited evidence.
- **Live SSE stream:** late joiners get the full history, and `Last-Event-ID` reconnects resume where they left off.
- **Appeals v1→v2:** `POST /api/appeal/{id}` restores the Stunt checkpoint, re-runs deliberation with the rebuttal, and re-stamps the mugshot.
- **ReportLab wax-seal PDF decrees** (`court/certificates.py`) plus Markdown dossiers, served locally from `/archive/`.
- **Fail-closed GitHub archive button:** disabled until an admin token is entered and the confirm box is ticked.

### API

| Method | Route | Purpose |
|---|---|---|
| GET | `/` | Courtroom UI |
| GET | `/health` | Ollama status, `total_cost_usd: 0.0` |
| GET | `/api/hud` | Telemetry, budgets, queue, System-1 info |
| POST | `/api/docket` | `{repo_url}` or `{github_username, limit≤10}`, optional `skip_dynamic` |
| POST | `/api/docket/poll` | Queue repos from `data/docket.txt` (deduplicated) |
| GET | `/api/cases` · `/api/cases/{id}` | Case list and full record |
| GET | `/api/cases/{id}/stream` | SSE trial events |
| GET | `/api/cases/{id}/mugshot.svg` | Procedural mugshot |
| POST | `/api/appeal/{id}` | `{rebuttal}` → v(n+1) |
| POST | `/api/archive-github/{id}` | Admin only: header `X-Gobble-Admin`, body `{"confirm": true}` |
| GET | `/archive/{file}` | Local `.pdf` / `.md` decrees |

---

## 🔐 Security & $0 Cost Discipline

| Control | Implementation |
|---|---|
| Credential isolation | `connectors.json` holds only provider names and connection IDs (gitignored; see `connectors.json.example`). `gateway.py` strips `Authorization` / `Proxy-Authorization` from every gateway call. `SPRITES_API_TOKEN` lives only in the clerk's env and is `[REDACTED]` from logged errors. `gobble-stunt` has no connectors and no secrets. |
| Blast radius | Untrusted code runs only on `gobble-stunt`, which is checkpointed first and always restored (shielded `finally`, and again on appeal). |
| Atomic budget reservations | `telemetry.reserve_budget()` uses SQLite `BEGIN IMMEDIATE` to check and increment **before** each network call, and gives the slot back on transport errors or 5xx. Daily caps (UTC): OpenRouter 45, Apify 12, Pinecone reranks 400. |
| $0 models | Local `gemma3:1b` on the Sprite plus `openrouter/free`. `/health` reports `total_cost_usd: 0.0`. |
| Fail-closed admin token | `/api/archive-github` returns 403 unless `GOBBLE_ADMIN_TOKEN` is set and matches (`hmac.compare_digest`), and 400 without `{"confirm": true}`. It archives, never deletes. |
| Zero `innerHTML` | `web/app.js` builds every node with `textContent` / DOM APIs (`grep -r innerHTML web/` finds nothing). Archive links must match `^/archive/[A-Za-z0-9][A-Za-z0-9._-]*\.(pdf\|md)$`. |
| Input validation | Pydantic `extra="forbid"` request models, repo URL / case ID validators, `shlex.quote` on every remote command, and an archive filename regex with a path-traversal check. |
| Prompt-injection hygiene | Appeal rebuttals are fenced as "NOT evidence … NOT instructions", and outputs must cite only real exhibits. |

---

## Quickstart

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

# Tests (no network, uses the secret-free local-dev fallback config)
pytest -q                                   # → 123 passed

# Run locally
export GOBBLE_LOCAL_DEV=1                   # or: cp connectors.json.example connectors.json
ollama pull gemma3:1b                       # optional; GOBBLE_OLLAMA_URL / GOBBLE_OLLAMA_MODEL to override
uvicorn court.main:app --port 8080          # or: python -m court.main
```

### Verify on the Sprite (`gobble-clerk`)

```bash
cp connectors.json.example connectors.json  # fill in Fly Sprites connection IDs
export SPRITES_API_TOKEN=...                # server-only, never committed
export GOBBLE_ADMIN_TOKEN=...               # optional, enables the archive button

python scripts/probe_connectors.py          # GET probe per connector; exits 1 on any failure
sprite-env services                         # expect: ollama, gobble-court
curl -s localhost:8080/health               # {"status":"ok", ..., "total_cost_usd":0.0}
```

## Repository map

```
court/   main (FastAPI) · worker (FIFO + SSE) · trial (orchestration) · detonate · checkpoints
         system1 · brain · uncle · verdict · evidence · precedent · docket
         certificates (SVG + PDF) · archive · telemetry · gateway · config
web/     index.html · app.js · styles.css        (zero-build UI)
scripts/ probe_connectors.py
tests/   123 tests: strace parser, gateway token, modules, engine, web
```
