"""
LLM interpretation layer.

The deterministic pandas spine (analysis.py) has already computed every number.
This module hands those numbers -- and ONLY those numbers -- to the Anthropic
model the user picked in the UI, and asks it to write the hedged "Read:" prose
for each pipeline step plus a sponsor-ready summary.

Hard contract enforced here:
  * The model receives computed numbers, never the raw dataset -> it cannot invent
    figures; it can only reference what the spine produced.
  * Small-n discipline: it must attach t-stats / directional caveats.
  * Rejected hypotheses are first-class output and must be kept.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict

from anthropic import Anthropic

# UI label -> concrete model id (per the current Claude line-up).
MODEL_CATALOG = {
    "haiku":  {"id": "claude-haiku-4-5-20251001", "label": "Claude Haiku 4.5",
               "blurb": "Fastest / cheapest — good for a quick readout."},
    "sonnet": {"id": "claude-sonnet-4-6", "label": "Claude Sonnet 4.6",
               "blurb": "Balanced speed and analytical depth."},
    "opus":   {"id": "claude-opus-4-8", "label": "Claude Opus 4.8",
               "blurb": "Deepest reasoning — best hedging and nuance."},
}
DEFAULT_MODEL = "sonnet"


SYSTEM_PROMPT = """\
You are the interpretation leaf of a fixed, deterministic clinical-trial site
engagement funnel pipeline. A pandas layer has ALREADY computed every number and
every chart. You do not compute anything and you never invent a figure.

Absolute rules:
1. Every quantitative claim you make must come from the JSON `results` you are
   given. If a number is not in that JSON, you may not state it.
2. n is small (~30 site-weeks). Every coefficient/correlation is DIRECTIONAL.
   Attach the t-stat (from step6) or an explicit "directional only" caveat to
   every quantitative claim. Never phrase a directional finding as settled fact.
3. `projected_enrolls` is MODELED enrollment, not observed. STEP 0 determined it
   is near-deterministically derived from svb_patients x convo_to_svb_rate
   (R^2 ~ 0.98), so those columns are excluded from the driver regressions to
   avoid circularity. The last REAL event is svb_patients (a booked screening
   visit). Frame the target as "projected (modeled)" throughout.
4. Falsification is first-class: where the results reject a mechanism (e.g. a
   lever with |t|<2, or avg_days_to_sv weakly correlated), say REJECTED plainly.
   Never restate a rejected guess as if confirmed.
5. Surface choice parameters (median split thresholds, |t|>2 cutoff) and note
   results depend on them.

Output ONLY a single JSON object, no prose outside it, matching exactly this schema:
{
  "step0": "<2-4 sentence Read>",
  "step1": "<2-4 sentence Read>",
  "step2": "<2-4 sentence Read>",
  "step3": "<2-4 sentence Read>",
  "step4": "<2-4 sentence Read>",
  "step5": "<2-4 sentence Read>",
  "step6": "<2-4 sentence Read>",
  "step7": "<2-4 sentence Read>",
  "step8": "<2-4 sentence Read>",
  "step9": "<2-4 sentence Read>",
  "step10": "<2-4 sentence Read>",
  "summary": {
    "concentration_risk": "<1-2 sentences naming the top contributor & its share>",
    "bottleneck_stage": "<1-2 sentences naming the funnel bottleneck step & rate>",
    "urgent_site": "<1-2 sentences: the site with the steepest negative trend>",
    "actionable_zeros": "<1-2 sentences: high-demand-but-zero rows, or state none>",
    "misallocated_lead": "<1-2 sentences: any site whose cumulative share contradicts its trend>",
    "action_plan": ["<imperative action 1>", "<action 2>", "<action 3>"]
  }
}
Each "Read" interprets the numbers for a sponsor: what it means and how sure we
can be. No filler, no restating the raw table. Keep SVB framed as the last real
event and the target as projected/modeled.
"""


def get_client(api_key: str | None = None) -> Anthropic:
    key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError(
            "No ANTHROPIC_API_KEY found. Add it to the .env file "
            "(copy .env.example to .env and paste your key).")
    return Anthropic(api_key=key)


def _extract_json(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        # strip ```json ... ``` fences
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip("` \n")
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1:
        text = text[start:end + 1]
    return json.loads(text)


def interpret(numbers: Dict[str, Any], model_key: str = DEFAULT_MODEL,
              api_key: str | None = None) -> Dict[str, Any]:
    """Run the interpretation call. Returns dict of per-step Reads + summary."""
    model_key = model_key if model_key in MODEL_CATALOG else DEFAULT_MODEL
    model_id = MODEL_CATALOG[model_key]["id"]
    client = get_client(api_key)

    user_msg = (
        "Here is the computed `results` JSON from the deterministic pipeline. "
        "Write the interpretation JSON per the schema. Use only these numbers.\n\n"
        + json.dumps(numbers, indent=1)
    )

    resp = client.messages.create(
        model=model_id,
        max_tokens=4096,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
    )
    raw = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    try:
        parsed = _extract_json(raw)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Model did not return valid JSON: {e}\n---\n{raw[:800]}")

    return {
        "model_key": model_key,
        "model_id": model_id,
        "model_label": MODEL_CATALOG[model_key]["label"],
        "usage": {
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens,
        },
        "reads": parsed,
    }
