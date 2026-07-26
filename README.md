# Site Engagement Funnel Engine

A local web app that runs a **fixed, deterministic pipeline** over the clinical-trial
site engagement data (`site data.xlsx`) and produces a sponsor-ready readout.

- **Numbers & charts are computed deterministically** in pandas/numpy (`backend/analysis.py`).
  The LLM never touches a figure — it can't fabricate a number it wasn't given.
- **The model you pick in the UI** (Haiku / Sonnet / Opus) only writes the hedged
  *"Read:"* interpretation at each pipeline leaf, plus the final summary
  (`backend/agent.py`).
- **Your API key lives only in a separate `.env` file** — never hard-coded, never
  sent from the browser.

## The pipeline (runs in fixed order; gates are blocking)

| Step | What it does |
|---|---|
| 0 | Metric-integrity gate — is `projected_enrolls` observed or derived? (found: **derived**, R²≈0.98 vs `svb × convo_to_svb_rate`) |
| 1 | Data-integrity gate — shape, nulls, funnel monotonicity, grain |
| 2 | Contribution analysis — concentration risk |
| 3 | Funnel at three grains — pooled / per-site / site×week |
| 4 | Zero-target segmentation — actionable vs benign zeros |
| 5 | Anomaly / spike scan — organic vs artifact |
| 6 | Driver analysis — within-site fixed effects, one lever per regression |
| 7 | Correlation heatmap |
| 8 | Effort vs outcome |
| 9 | Good vs bad benchmark (median split) |
| 10 | Trend / trajectory per site |

Canonical funnel order: `qualified_applies → total_convos → svb_patients → projected_enrolls`.
`svb_patients` (booked screening visit) is the last **real** event; `projected_enrolls`
is **modeled**.

## Setup

```bash
cd automated-engine

# 1. Create the environment (once)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Add your Anthropic API key
#    Open .env and paste your key after ANTHROPIC_API_KEY=
#    (or: cp .env.example .env  and edit)

# 3. Run with uvicorn (ASGI)
cd backend
uvicorn app:app --host 127.0.0.1 --port 5001
#   ...or with autoreload during development:
#   uvicorn app:app --host 127.0.0.1 --port 5001 --reload
#   ...or just: python3 app.py   (same thing, calls uvicorn internally)
# -> open http://127.0.0.1:5001
```

> **Important:** the key is read from `.env` *at server startup*. If you paste or
> change the key, **restart uvicorn** so it reloads. `/api/config` shows
> `api_key_present: true` once it's picked up.

Then in the browser: **pick a model → Run analysis**.

- Without a key you can still run the **deterministic numbers + charts**
  (uncheck / it auto-disables "Generate LLM interpretation").
- With a key, the selected model writes the interpretation and summary.

## Files

```
automated-engine/
├─ site data.xlsx          # source data (sheet 1 = data, sheet 2 = column key)
├─ .env                    # your API key (gitignored)  ← paste key here
├─ .env.example            # template
├─ requirements.txt
├─ backend/
│  ├─ analysis.py          # deterministic pandas/numpy spine (owns every number)
│  ├─ agent.py             # Anthropic interpretation layer + model catalog
│  └─ app.py               # FastAPI (ASGI) server + /api/run — run via uvicorn
└─ frontend/
   └─ index.html           # single-page UI (model picker + readout)
```

## Notes on rigor

- n ≈ 30 site-weeks. Every coefficient/correlation is **directional**; the driver
  table reports t-stats (`|t|>2` = **, `|t|>2.8` = ***).
- Choice parameters (median split thresholds, |t| cutoff) are surfaced in the output.
- Rejected hypotheses are kept, not hidden.
