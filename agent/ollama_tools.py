"""Turn tool calls that a local model typed as text into real tool calls.

Some Ollama models answer with {"name": "read_file", "arguments": {...}} as plain
text (often inside ```json or <tool_call>), so nothing runs.
"""
import json
import re
import uuid

from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_ollama import ChatOllama

_STARTS = ("{", "<tool_call>", "```json", "```\n{")
_WRAPPERS = re.compile(r"(?:\s|```(?:json)?|</?tool_call>)*")


def _may_be_call(text: str) -> bool:
    """Could this reply, so far, still turn out to be a tool call?"""
    text = text.lstrip()
    return any(text.startswith(s) or s.startswith(text) for s in _STARTS)


def parse_calls(text: str) -> list[tuple[str, dict]]:
    """[(name, arguments)] if the whole reply is tool calls, else []."""
    decoder = json.JSONDecoder(strict=False)  # models put raw newlines inside strings
    calls, at = [], _WRAPPERS.match(text).end()
    while at < len(text):
        try:
            data, at = decoder.raw_decode(text, at)
        except json.JSONDecodeError:
            return []
        if not (isinstance(data, dict) and set(data) == {"name", "arguments"}
                and isinstance(data["name"], str) and isinstance(data["arguments"], dict)):
            return []
        calls.append((data["name"], data["arguments"]))
        at = _WRAPPERS.match(text, at).end()
    return calls


class OllamaWithTextCalls(ChatOllama):
    """ChatOllama that holds back a reply while it looks like a tool call, then converts it."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        chunks = super()._stream(messages, stop=stop, run_manager=run_manager, **kwargs)
        if not kwargs.get("tools"):
            yield from chunks
            return
        held, text = [], ""
        for chunk in chunks:
            held.append(chunk)
            text += chunk.text
            if not _may_be_call(text):  # an ordinary answer: stream the rest as it comes
                yield from held
                yield from chunks
                return
        calls = parse_calls(text)
        if not calls:
            yield from held
            return
        whole = held[0]
        for chunk in held[1:]:
            whole += chunk
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=[
                    {"name": name, "args": json.dumps(args), "id": uuid.uuid4().hex, "index": i}
                    for i, (name, args) in enumerate(calls)
                ],
                usage_metadata=whole.message.usage_metadata,
                response_metadata=whole.message.response_metadata,
            ),
            generation_info=whole.generation_info,
        )
