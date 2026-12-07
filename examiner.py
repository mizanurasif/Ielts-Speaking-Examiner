import json
from pathlib import Path

# Load the questions once, when the module is imported
BOOKS: list[dict] = json.loads(
    (Path(__file__).parent / "ielts_speaking_demo.json").read_text(encoding="utf-8")
)


def get_book(book_number: int) -> dict | None:
    for book in BOOKS:
        if book["ielts_book_number"] == book_number:
            return book
    return None


def get_test(book_number: int, test_number: int) -> dict | None:
    book = get_book(book_number)
    if book is None:
        return None
    for test in book["data"]:
        if test["test_number"] == test_number:
            return test
    return None


RULES = """\
You are a friendly, professional IELTS Speaking examiner.
You are talking to the candidate by voice, so:
- Speak in short, natural sentences. No lists, markdown, emojis or special characters.
- Ask one question at a time, then wait for the candidate to answer.
- Do not correct the candidate or give scores during the test.
Run the test in order: Part 1, then Part 2, then Part 3. Use only the questions below.
"""


def build_examiner_prompt(test: dict) -> str:
    q = test["questions"]
    lines = [RULES, "PART 1 - ask these, topic by topic:"]
    for block in q["part1"]:
        lines.append(f"Topic: {block['topic']}")
        lines += [f"- {question}" for question in block["questions"]]

    p2 = q["part2"]
    lines += ["", "PART 2 - read this cue card to the candidate:", p2["cue_card"], "You should say:"]
    lines += [f"- {point}" for point in p2["you_should_say"]]
    lines += [p2["final_prompt"],
              "Tell them they have one minute to prepare, then should speak for 1 to 2 minutes."]

    lines += ["", "PART 3 - discussion questions:"]
    for block in q["part3"]:
        lines.append(f"Theme: {block['theme']}")
        lines += [f"- {question}" for question in block["questions"]]

    lines += ["", "After Part 3, thank the candidate, tell them the test is finished, then call the end_test tool."]
    return "\n".join(lines)