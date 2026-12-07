# IELTS Speaking Examiner

Practise the IELTS Speaking test by talking to an AI examiner in your browser.

You pick a Cambridge IELTS book (11–20) and a test. Then you click **Start speaking**, and a voice examiner runs that test with you, the way a real examiner does:

- **Part 1:** short questions about familiar topics (home, work, hobbies…).
- **Part 2:** a cue card. You get one minute to prepare, then speak for 1–2 minutes.
- **Part 3:** a deeper discussion on the same theme.

When the test ends, a second AI model reads the transcript and gives you **band scores** for Fluency & Coherence, Lexical Resource and Grammatical Range & Accuracy. It also gives you an overall band, your strengths, and what to improve.

> Pronunciation is not scored. The grader only sees the text of what you said, not the audio.

---

## How it works

```
Browser (mic + speakers)
   │  WebRTC audio, both directions
   ▼
FastAPI server (main.py) ── starts one voice pipeline per session
   │
   ▼
Pipecat pipeline (bot.py)
   your voice → Whisper (speech → text, on your GPU)
              → Claude Haiku (the examiner: decides what to say next)
              → ElevenLabs (text → examiner's voice)
              → back to your speakers
   │
   ▼  when the test ends
Scoring (scoring.py) → Claude Sonnet grades the transcript → results/<session>.json
   │
   ▼
Browser shows your band scores
```

- The examiner speaks first, then asks one question at a time.
- When you stop talking, Silero VAD notices the pause and the examiner replies.
- After Part 3 the examiner says goodbye and ends the session itself, through an `end_test` tool. You can also click **End test** at any time.
- Either way, the test is graded, and the page shows the result when it's ready.

---

## Built with

| Part | Tool |
|---|---|
| Language and package manager | Python 3.13, [uv](https://docs.astral.sh/uv/) |
| Voice pipeline | [Pipecat](https://docs.pipecat.ai/) 1.18 |
| Web server and pages | [FastAPI](https://fastapi.tiangolo.com/) + Jinja2 templates |
| Browser ↔ server audio | WebRTC (Pipecat SmallWebRTC + `@pipecat-ai/client-js`, loaded from a CDN, no build step) |
| Speech-to-text | [Whisper](https://github.com/SYSTRAN/faster-whisper) `small.en`, running locally on an NVIDIA GPU (faster-whisper / CTranslate2) |
| Turn detection | Silero VAD |
| Examiner (LLM) | Claude Haiku 5.5 (`claude-haiku-5-5`) via the Anthropic API |
| Text-to-speech | [ElevenLabs](https://elevenlabs.io/) |
| Scoring | Claude Sonnet 5.5 (`claude-sonnet-5-5`) with structured outputs |

---

## Getting started

### 1. What you need

- **Python 3.13** and **[uv](https://docs.astral.sh/uv/getting-started/installation/)**.
- **An NVIDIA GPU** for Whisper. It was developed on a GTX 1650 with 4 GB, and Whisper `small.en` int8 uses about 0.5 GB. With no NVIDIA GPU, see [Running without a GPU](#running-without-an-nvidia-gpu).
- **An Anthropic API key:** <https://console.anthropic.com/>.
- **An ElevenLabs API key:** <https://elevenlabs.io/>.
- **A browser** with a microphone (Chrome, Edge or Firefox).

### 2. Install

```bash
git clone <this repo>
cd "IELTS Speaking Examiner"
uv sync
```

`uv sync` creates `.venv` and installs everything, including NVIDIA's cuBLAS and cuDNN libraries as Python packages. You don't need to install the CUDA Toolkit.

### 3. Add your API keys

Create a file named `.env` in the project folder:

```env
ClaudeAPI=sk-ant-...
elevenlabsTSS=sk_...
```

These are the project's own key names, not the usual `ANTHROPIC_API_KEY`. The code reads them by these names. `.env` is git-ignored, so never commit it.

### 4. Run

```bash
uv run fastapi dev
```

Open <http://127.0.0.1:8000>, then:

1. Pick a book in the left drawer, then click a test and choose **Start test**.
2. Click **Start speaking** and allow the microphone.
3. Talk to the examiner. The transcript appears on the page as you go.
4. The test ends by itself after Part 3, or you can click **End test**.
5. Wait about 10–20 seconds while it says `scoring…`. Your band scores then appear under the transcript.

The first session takes a few seconds longer to start because Whisper downloads its model. That's about 500 MB, saved to your Hugging Face cache, and it only happens once.

> **Tip:** `fastapi dev` restarts the server whenever you save a `.py` file, and that ends any live voice session. Don't edit code during a test, or use `uv run fastapi run` instead.

### Try the voice bot on its own (no website)

```bash
uv run bot.py
```

Then open <http://localhost:7860/client> and click **Connect**. This uses Pipecat's built-in test page and a general examiner prompt, not a specific book or test.

---

## Project structure

```
main.py                 FastAPI app: book/test pages, WebRTC signalling (/api/offer), results API
bot.py                  The Pipecat voice pipeline for one session (+ the end_test tool)
examiner.py             Loads the question bank and builds the examiner prompt for a test
scoring.py              Grades the finished transcript with Claude Sonnet, saves results/<id>.json
ielts_speaking_demo.json  Question bank: books 11–20, 4 tests each (Part 1 / Part 2 / Part 3)
templates/              Jinja2 pages
  layout.html.jinja2      shared layout (header, drawer, CSS)
  home / book / test      the three pages
  components/             drawer, test card, start dialog, voice session (the JS client)
results/                Saved scores (created at runtime)
```

### API routes

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Home: choose a book |
| GET | `/books/{book}` | The tests in a book |
| GET | `/books/{book}/tests/{test}` | The test page, with the voice examiner |
| POST | `/api/offer` | WebRTC offer from the browser. Starts a bot for this session. |
| PATCH | `/api/offer` | WebRTC ICE candidates |
| GET | `/api/results/{session_id}` | The score for a session (404 until it's ready) |

---

## Configuration

| What | Where |
|---|---|
| Examiner voice | `ELEVENLABS_VOICE_ID` in `bot.py`. Copy any Voice ID from the ElevenLabs Voice Library. |
| Examiner model | `model="claude-haiku-5-5"` in `bot.py`. Use a fast model so replies don't lag. |
| Scoring model and rubric | `model=` and `SCORING_PROMPT` in `scoring.py` |
| Examiner rules | `RULES` and `build_examiner_prompt()` in `examiner.py` |
| Questions | `ielts_speaking_demo.json` |

### Running without an NVIDIA GPU

In `bot.py`, change the Whisper settings to:

```python
stt = WhisperSTTService(device="cpu", compute_type="int8", ...)
```

It works, but transcription is slower, so the examiner takes longer to reply.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `cublas64_12.dll is not found` | Run `uv sync` again. `bot.py` adds `.venv/Lib/site-packages/nvidia/*/bin` to the DLL path on Windows, so these packages must be installed. |
| You hear the greeting but the examiner never replies | Check the server log for STT errors. Also check the right microphone is selected in your browser. |
| Status stays at `scoring…` and then says "no result" | Check the server log for `Scoring failed`. The usual causes are a wrong `ClaudeAPI` key or no API credit. |
| "The test was too short to score" | Answer at least 3 questions before ending the test. |
| The page shows a 500 error | Read the traceback in the terminal running `fastapi dev`. |

---

## Costs

- **Free:** Whisper runs locally.
- **Paid per use:** the examiner (Claude Haiku), the voice (ElevenLabs characters), and one Claude Sonnet call per graded test. Check your usage dashboards on each service.

## Roadmap

- Local text-to-speech (Kokoro) to remove the ElevenLabs cost
- Part 2 timer (1 min preparation, 2 min speaking)
- Load Whisper once at startup instead of once per session
- A page that lists past results
