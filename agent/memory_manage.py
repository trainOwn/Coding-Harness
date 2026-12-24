"""Short-term chat memory: the last few questions and final answers, no tool calls or results."""

MAX_TURNS = 3
_history: list[dict] = []


def with_history(text: str) -> list[dict]:
    """Messages to send to the model: recent turns plus the new question."""
    return _history + [{"role": "user", "content": text}]


def remember(text: str, answer: str) -> None:
    """Save a finished turn and drop the oldest beyond MAX_TURNS."""
    _history.extend([
        {"role": "user", "content": text},
        {"role": "assistant", "content": answer},
    ])
    del _history[:-MAX_TURNS * 2]  # one turn = 2 messages


if __name__ == "__main__":
    for i in range(5):
        remember(f"q{i}", f"a{i}")
    assert [m["content"] for m in with_history("new")] == ["q2", "a2", "q3", "a3", "q4", "a4", "new"]
    assert len(_history) == MAX_TURNS * 2  # with_history must not modify it
    print("ok")
