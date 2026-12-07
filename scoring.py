"""Grade a finished IELTS Speaking test with Claude Sonnet."""

import json
import os
import uuid
from pathlib import Path

from anthropic import AsyncAnthropic
from loguru import logger
from pydantic import BaseModel

RESULTS_DIR = Path(__file__).parent / "results"


class Criterion(BaseModel):
    band: float
    comment: str


class IELTSResult(BaseModel):
    fluency_and_coherence: Criterion
    lexical_resource: Criterion
    grammatical_range_and_accuracy: Criterion
    overall_band: float
    strengths: list[str]
    improvements: list[str]


SCORING_PROMPT = """\
You are an experienced IELTS Speaking examiner. Grade the candidate in the transcript
using the official IELTS Speaking band descriptors (bands 0-9, in steps of 0.5) for:
Fluency and Coherence, Lexical Resource, Grammatical Range and Accuracy.
The transcript comes from speech recognition: ignore small recognition errors,
and do not grade pronunciation (you can't hear the audio).
overall_band is the average of the three bands, rounded to the nearest 0.5.
Give 2-3 strengths and 2-3 concrete improvements, quoting the candidate where useful."""


def result_path(session_id: str) -> Path:
    # uuid.UUID() raises ValueError for anything that isn't a UUID,
    # so nobody can use a name like "../../main" to touch other files.
    return RESULTS_DIR / f"{uuid.UUID(session_id)}.json"


def transcript_from(messages) -> str:
    """Turn the bot's conversation into 'Examiner: ... / Candidate: ...' lines."""
    lines = []
    for m in messages:
        if not isinstance(m, dict) or not isinstance(m.get("content"), str):
            continue                                  # skip tool calls and special messages
        if m["role"] == "user":
            lines.append(f"Candidate: {m['content']}")
        elif m["role"] == "assistant":
            lines.append(f"Examiner: {m['content']}")
    return "\n".join(lines)


async def score_test(messages) -> dict | None:
    transcript = transcript_from(messages)
    if transcript.count("Candidate:") < 3:
        return None                                   # too short to grade
    # Create the client here, not at import time: .env is loaded by bot.py after imports.
    client = AsyncAnthropic(api_key=os.getenv("ClaudeAPI"))
    response = await client.beta.messages.parse(
        model="claude-sonnet-5-5",
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                          # if Sonnet declines, the API retries on another model
        system=SCORING_PROMPT,
        messages=[{"role": "user", "content": f"<transcript>\n{transcript}\n</transcript>"}],
        output_format=IELTSResult,                    # Claude must answer in exactly this shape
    )
    if response.stop_reason == "refusal" or response.parsed_output is None:
        return None
    return response.parsed_output.model_dump()


async def save_result(session_id: str, messages) -> None:
    """Score the test and write results/<session_id>.json (always write something, so the page stops waiting)."""
    path = result_path(session_id)
    RESULTS_DIR.mkdir(exist_ok=True)
    try:
        result = await score_test(messages)
    except Exception:
        logger.exception("Scoring failed")
        result = None
    data = result or {"error": "The test was too short to score, or scoring failed."}
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info(f"Result saved: {path.name}")