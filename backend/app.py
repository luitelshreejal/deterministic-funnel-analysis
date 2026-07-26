"""
FastAPI (ASGI) server for the Site Engagement Funnel Analysis engine.
Run with uvicorn -- see the commands at the bottom of this file / the README.

Flow:
  1. Frontend loads model catalog + a key-present flag from /api/config.
  2. User picks a model (haiku / sonnet / opus) and clicks Run.
  3. /api/run executes the deterministic pandas spine, then the chosen model
     interprets the computed numbers. Charts (base64) + Reads come back together.

The Anthropic API key is read ONLY from the separate .env file (never hard-coded,
never sent from the browser). See .env.example.
"""

from __future__ import annotations

import os
import traceback
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

import analysis
import agent

# Resolve project paths relative to this file so it runs from any CWD.
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
FRONTEND_DIR = PROJECT_DIR / "frontend"
DATA_PATH = PROJECT_DIR / "site data.xlsx"
ENV_PATH = PROJECT_DIR / ".env"

# Load the SEPARATE .env file that holds ANTHROPIC_API_KEY.
# override=True so a freshly pasted key wins over any stale shell env var.
load_dotenv(ENV_PATH, override=True)

app = FastAPI(title="Site Engagement Funnel Engine")


class RunRequest(BaseModel):
    model: str = agent.DEFAULT_MODEL
    interpret: bool = True


@app.get("/")
def index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/config")
def config():
    """Model catalog + whether a key is present, so the UI can guide the user."""
    key_present = bool(os.environ.get("ANTHROPIC_API_KEY"))
    catalog = [
        {"key": k, "id": v["id"], "label": v["label"], "blurb": v["blurb"]}
        for k, v in agent.MODEL_CATALOG.items()
    ]
    return {
        "models": catalog,
        "default_model": agent.DEFAULT_MODEL,
        "api_key_present": key_present,
        "env_file": str(ENV_PATH),
        "data_file": DATA_PATH.name,
        "data_present": DATA_PATH.exists(),
    }


@app.post("/api/run")
async def run(req: RunRequest):
    if not DATA_PATH.exists():
        return JSONResponse({"error": f"Data file not found: {DATA_PATH}"},
                            status_code=400)
    try:
        # 1) Deterministic spine -- owns every number. Run off the event loop.
        result = await run_in_threadpool(analysis.run_full_analysis, str(DATA_PATH))
        numbers, figures = analysis.split_numbers_and_figures(result)

        payload = {
            "meta": result["meta"],
            "numbers": numbers,
            "figures": figures,
        }

        # 2) LLM interpretation with the user-selected model (optional toggle).
        #    This is a blocking API call (~10-60s), so keep it in the threadpool.
        if req.interpret:
            try:
                interp = await run_in_threadpool(
                    agent.interpret, numbers, req.model)
                payload["interpretation"] = interp
            except Exception as e:  # noqa: BLE001 -- bad key / API / JSON errors
                payload["interpretation_error"] = f"{type(e).__name__}: {e}"

        return payload
    except Exception as e:  # noqa: BLE001
        return JSONResponse(
            {"error": str(e), "trace": traceback.format_exc()}, status_code=500)


# Serve the rest of the frontend (CSS/JS/assets) at the root.
app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")


if __name__ == "__main__":
    # Convenience launcher: `python3 backend/app.py`
    import uvicorn
    port = int(os.environ.get("PORT", "5001"))
    print(f"\n  Site Engagement Funnel engine -> http://127.0.0.1:{port}\n")
    uvicorn.run("app:app", host="127.0.0.1", port=port, reload=False)
