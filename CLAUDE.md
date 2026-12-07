# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

A voice IELTS Speaking examiner: the browser talks to a Pipecat bot over WebRTC, the bot runs the IELTS Speaking test (Parts 1–3), and a separate scoring pass grades the transcript afterwards.

Environment: Python 3.12 on Windows, GTX 1650 (4 GB VRAM). Use `uv` for everything. Don't use pip, venv or poetry.

## Commands

```bash
uv sync                      # install deps from pyproject/uv.lock
uv add <pkg>                 # add a dependency (never pip install)
uv run server.py             # start FastAPI + serve static/index.html
```

There is no build step for the frontend.

## Hard rules: Pipecat 1.x only

- Before writing or changing Pipecat code, read the docs index at https://docs.pipecat.ai/llms.txt and follow the links to the relevant pages. Pipecat APIs changed a lot in 1.x, and memory of older versions will be wrong.
- Use `LLMContext` + `LLMContextAggregatorPair` for conversation context.
- Configure services with their `Service.Settings(...)` objects.
- **Never** use `OpenAILLMContext`, `create_context_aggregator`, or `InputParams`. They are removed or deprecated.

## Architecture

Keep it to these small files. Don't split them into packages.


| File                | Role                                                                                                                                  |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| `server.py`         | FastAPI app. Serves`static/index.html` and handles SmallWebRTC signaling (offer/answer). Starts one `bot.py` pipeline per connection. |
| `bot.py`            | Builds and runs the Pipecat pipeline for one session.                                                                                 |
| `examiner.py`       | Examiner system prompt and LLM tool definitions (how the test moves through its parts).                                               |
| `scoring.py`        | Post-session grading of the transcript with`claude-sonnet-5-5`.                                                                       |
| `questions.json`    | Question bank for Part 1 / Part 2 (cue card) / Part 3.                                                                                |
| `static/index.html` | The whole frontend: plain JS, Pipecat JS client imported as an ESM module from a CDN.                                                 |

Pipeline (in `bot.py`):

```
SmallWebRTCTransport.input()
  → Soniox STT API or WhisperSTTService (model small.en, device cuda, compute_type int8)
  → user context aggregator
  → AnthropicLLMService (claude-haiku-5-5; prompt + tools from examiner.py)
  → ElevenLabs TTS API or KokoroTTSService (voice bf_emma)
  → SmallWebRTCTransport.output()
  → assistant context aggregator
```

- The live examiner uses Haiku because it answers fast. Scoring is a separate, non-real-time Sonnet call on the finished transcript, so keep it out of the pipeline.
- The GPU has only 4 GB. Whisper `small.en` int8 is chosen to fit next to Kokoro. Don't move to larger STT/TTS models without checking VRAM.
- Whisper on CUDA (Windows) gets cuBLAS/cuDNN from the `nvidia-cublas-cu12` / `nvidia-cudnn-cu12` pip packages, not a CUDA Toolkit install. Windows doesn't search their `.venv/Lib/site-packages/nvidia/*/bin` folders, so `bot.py` adds them to the DLL search path at import time (`_use_nvidia_dlls_from_venv`). Without that you get `cublas64_12.dll is not found`. `nvidia-cublas-cu12` is pinned to `12.9.2.10` because newer releases ship no Windows wheels.

## Secrets / `.env`

`.env` uses non-standard key names, so read them explicitly and pass them in. SDK defaults such as `ANTHROPIC_API_KEY` won't find them.

- `ClaudeAPI`: Anthropic API key (examiner LLM + scoring).
- `SonixSST`, `elevenlabsTSS`: keys for hosted STT/TTS. The current stack doesn't use them (Whisper and Kokoro run locally).
