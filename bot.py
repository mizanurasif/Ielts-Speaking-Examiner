"""IELTS Speaking Examiner - the voice pipeline (step 1: no FastAPI yet).

How audio flows through the bot:

    your microphone
        -> transport.input()    receives audio from the browser over WebRTC
        -> stt                  Whisper (on your GPU) turns speech into text
        -> user_aggregator      detects when you stop talking, adds your words to the context
        -> llm                  Claude Haiku decides what the examiner says next
        -> tts                  ElevenLabs turns that text back into speech
        -> transport.output()   sends the audio back to the browser
        -> assistant_aggregator adds what the examiner said to the context
    your speakers

Run it:

    uv run bot.py

Then open http://localhost:7860/client in your browser, click Connect and talk.
"""

import os
import sys
import sysconfig
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.frames.frames import LLMRunFrame, FunctionCallResultProperties
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.anthropic.llm import AnthropicLLMService
from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
from pipecat.services.whisper.stt import WhisperSTTService
from pipecat.transcriptions.language import Language
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.workers.runner import WorkerRunner
from examiner import build_examiner_prompt, get_test
from pipecat.services.llm_service import FunctionCallParams
from scoring import save_result
# Read API keys from the .env file.
# Our .env uses its own key names, so we read each one by name below.
load_dotenv(override=True)


def _use_nvidia_dlls_from_venv() -> None:
    """Let Whisper find NVIDIA's GPU libraries (cuBLAS, cuDNN) on Windows.

    Whisper runs on the GPU through CUDA, which needs cuBLAS and cuDNN.
    We install them as Python packages (nvidia-cublas-cu12, nvidia-cudnn-cu12)
    instead of installing the CUDA Toolkit. Their DLLs end up in
    .venv/Lib/site-packages/nvidia/<name>/bin, a folder Windows doesn't search,
    so we add each of those folders to the DLL search path here.
    """
    if sys.platform != "win32":
        return
    nvidia_dir = Path(sysconfig.get_paths()["purelib"]) / "nvidia"
    for bin_dir in nvidia_dir.glob("*/bin"):
        os.add_dll_directory(str(bin_dir))
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ["PATH"]


_use_nvidia_dlls_from_venv()

# A premade ElevenLabs voice with a British accent ("Alice").
# To use another voice, copy its Voice ID from the ElevenLabs Voice Library.
ELEVENLABS_VOICE_ID = "Xb7hH8MSUJpSbSDYk0k2"

# For now this is a placeholder. Later it moves to examiner.py along with
# the question bank and the tools that move the test through Parts 1, 2 and 3.
EXAMINER_PROMPT = """\
You are a friendly, professional IELTS Speaking examiner.
You are talking to the candidate by voice, so:
- Speak in short, natural sentences. No lists, markdown, emojis or special characters.
- Ask one question at a time, then wait for the candidate to answer.
- Do not correct the candidate or give scores during the test.
Start with Part 1: ask simple questions about home, work or studies.
"""
async def end_test(params: FunctionCallParams):
    """End the speaking test. Call this right after you have thanked the candidate and said goodbye."""
    # run_llm=False: don't let Claude speak again after this.
    await params.result_callback({"ended": True}, properties=FunctionCallResultProperties(run_llm=False))
    # EndFrame goes through the pipeline after the goodbye audio, then everything stops.
    await params.pipeline_worker.stop_when_done()

async def run_bot(transport: BaseTransport, runner_args: RunnerArguments) -> None:
    """Build the pipeline for one candidate session and run it until they leave.

    This function only needs a transport (the audio connection to the browser).
    Who creates that transport doesn't matter: today it's Pipecat's development
    runner, in step 2 it will be our own FastAPI server. That's why the
    pipeline lives here and not in bot().
    """
    logger.info("Starting IELTS examiner bot")

    # --- 1. The three AI services -------------------------------------------

    # Speech-to-Text: Whisper, running locally on your GPU (free, no API key).
    #   model "small.en"   English-only small model: accurate enough, and fits in 4 GB VRAM.
    #   device "cuda"      run on the NVIDIA GPU (use "cpu" if the GPU gives trouble; much slower).
    #   compute_type int8  stores the model weights as 8-bit numbers: less memory, faster.
    # The first run downloads the model (~500 MB) to your Hugging Face cache.
    # Whisper transcribes after you stop speaking (the VAD decides when),
    # so it waits for the whole sentence instead of streaming words like Soniox.
    stt = WhisperSTTService(
        device="cuda",
        compute_type="int8",
        settings=WhisperSTTService.Settings(model="small.en", language=Language.EN),
    )

     # Which test? The browser sends {"book": 11, "test": 1}; it arrives in runner_args.body.
    body = runner_args.body or {}
    test = get_test(body.get("book"), body.get("test"))
    prompt = build_examiner_prompt(test) if test else EXAMINER_PROMPT

    # The examiner's brain: Claude Haiku (fast, so it can answer without long pauses).
    # The system prompt goes in Settings as system_instruction.
    llm = AnthropicLLMService(
        api_key=os.getenv("ClaudeAPI"),
        settings=AnthropicLLMService.Settings(
            model="claude-haiku-5-5",
            system_instruction=prompt,
        ),
    )

    # Text-to-Speech: ElevenLabs (cloud).
    tts = ElevenLabsTTSService(
        api_key=os.getenv("elevenlabsTSS"),
        settings=ElevenLabsTTSService.Settings(voice=ELEVENLABS_VOICE_ID),
    )

    # --- 2. Conversation memory -----------------------------------------------

    # LLMContext holds the whole conversation (every candidate turn and examiner turn).
    context = LLMContext(tools=[end_test])

    # The aggregator pair keeps that context up to date:
    #   user_aggregator      collects the candidate's words and, when they stop
    #                        speaking, sends the conversation so far to the LLM.
    #   assistant_aggregator saves the examiner's reply back into the context.
    # Silero VAD (voice activity detection) is what notices you've stopped speaking.
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=SileroVADAnalyzer()),
    )

    # --- 3. The pipeline: processors in the order audio/text flows through them ---

    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            tts,
            transport.output(),
            assistant_aggregator,
        ]
    )

    # A PipelineWorker runs the pipeline. Metrics print timing info
    # (e.g. how long the LLM took) to the logs, which helps with latency.
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(enable_metrics=True, enable_usage_metrics=True),
    )

    # The WorkerRunner starts the worker and keeps it running.
    runner = WorkerRunner(handle_sigint=runner_args.handle_sigint)
    await runner.add_workers(worker)

    # --- 4. Events: what to do when the candidate connects and leaves ---------

    @worker.rtvi.event_handler("on_client_ready")
    async def on_client_ready(rtvi):
        # The browser is connected and ready, so the examiner speaks first.
        # A "developer" message is an instruction to the model, not something
        # the candidate said. LLMRunFrame tells the LLM to respond now.
        context.add_message(
            {
                "role": "developer",
                "content": "Greet the candidate, introduce yourself as the examiner "
                "and ask for their full name.",
            }
        )
        await worker.queue_frames([LLMRunFrame()])

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info("Candidate connected")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        # The candidate left, so stop the pipeline.
        logger.info("Candidate disconnected")
        await runner.cancel()

    # --- 5. Run until the session ends ------------------------------------------
    await runner.run()
    # --- 6. Session over (end_test or End test button): grade it -----------------
    session_id = body.get("session_id")
    if session_id:
        await save_result(session_id, context.get_messages())

async def bot(runner_args: RunnerArguments):
    """Entry point that Pipecat's development runner calls for each new session.

    create_transport() builds the audio connection. We only say what we need:
    for a WebRTC browser connection, audio in and audio out (no video).
    """
    transport = await create_transport(
        runner_args,
        {
            "webrtc": lambda: TransportParams(
                audio_in_enabled=True,
                audio_out_enabled=True,
            ),
        },
    )
    await run_bot(transport, runner_args)


if __name__ == "__main__":
    # Pipecat's development runner: starts a local web server with a ready-made
    # test page at http://localhost:7860/client, and calls bot() for each connection.
    from pipecat.runner.run import main

    main()
