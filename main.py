"""IELTS Speaking Practice - web pages (FastAPI + Jinja2).

Run it:

    uv run fastapi dev

Then open http://127.0.0.1:8000

Pages:
    /                                   pick a book from the left drawer
    /books/{book_number}                the tests in that book (click one to start)
    /books/{book_number}/tests/{test}   the test itself (voice examiner goes here later)
"""

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.templating import Jinja2Templates

from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, Body
from pipecat.runner.types import SmallWebRTCRunnerArguments
from pipecat.transports.smallwebrtc.request_handler import (
    SmallWebRTCPatchRequest,
    SmallWebRTCRequest,
    SmallWebRTCRequestHandler,
)

from bot import bot
from scoring import result_path

# Handles the WebRTC connection setup between the browser and the bot
webrtc = SmallWebRTCRequestHandler()


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield                   # the server runs here
    await webrtc.close()    # on shutdown: close any open voice connections


app = FastAPI(lifespan=lifespan)

templates = Jinja2Templates(directory="templates")

# Load the question bank once, when the server starts.
# It's a list of books: [{"ielts_book_number": 11, "data": [tests...]}, ...]
BOOKS: list[dict] = json.loads(
    Path("ielts_speaking_demo.json").read_text(encoding="utf-8")
)


# --- Helpers ------------------------------------------------------------------


def get_book(book_number: int) -> dict:
    """Find a book by its number, or answer 404 if it doesn't exist."""
    for book in BOOKS:
        if book["ielts_book_number"] == book_number:
            return book
    raise HTTPException(status.HTTP_404_NOT_FOUND, f"Book {book_number} not found")


def get_test(book: dict, test_number: int) -> dict:
    """Find a test inside a book, or answer 404 if it doesn't exist."""
    for test in book["data"]:
        if test["test_number"] == test_number:
            return test
    raise HTTPException(
        status.HTTP_404_NOT_FOUND,
        f"Test {test_number} not found in book {book['ielts_book_number']}",
    )


def render(request: Request, template: str, **context):
    """Render a page. Every page gets `books`, because the drawer in the layout needs them."""
    return templates.TemplateResponse(
        request, template, {"books": BOOKS, "active_book": None, **context}
    )


# --- Routes -------------------------------------------------------------------


@app.get("/")
async def home(request: Request):
    return render(request, "home.html.jinja2")


@app.get("/books/{book_number}")
async def book_page(request: Request, book_number: int):
    book = get_book(book_number)
    return render(request, "book.html.jinja2", book=book, active_book=book_number)


@app.get("/books/{book_number}/tests/{test_number}")
async def test_page(request: Request, book_number: int, test_number: int):
    book = get_book(book_number)
    test = get_test(book, test_number)
    return render(
        request, "test.html.jinja2", book=book, test=test, active_book=book_number
    )
@app.post("/api/offer")
async def offer(background_tasks: BackgroundTasks, body: dict = Body()):
    """The browser asks to start a voice call. We answer it and start a bot for it."""
    # from_dict accepts the browser's "requestData" ({"book": .., "test": ..}).
    # Don't type the parameter as SmallWebRTCRequest: FastAPI would drop requestData.
    request = SmallWebRTCRequest.from_dict(body)

    async def on_connection(connection):
        runner_args = SmallWebRTCRunnerArguments(
            webrtc_connection=connection,
            body=request.request_data or {},
        )
        background_tasks.add_task(bot, runner_args)  # runs the pipeline in the background

    return await webrtc.handle_web_request(
        request=request, webrtc_connection_callback=on_connection
    )

@app.patch("/api/offer")
async def ice_candidate(request: SmallWebRTCPatchRequest):
    """The browser sends extra network routes (ICE candidates) while connecting."""
    await webrtc.handle_patch_request(request)
    return {"status": "success"}

@app.get("/api/results/{session_id}")
async def get_result(session_id: str):
    try:
        path = result_path(session_id)
    except ValueError:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Bad session id")
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Not ready yet")
    return json.loads(path.read_text(encoding="utf-8"))