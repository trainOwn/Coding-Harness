"""The agent and one turn of it, as events the interface (tui.py) can show."""
from langchain.agents import create_agent
from langgraph.errors import GraphRecursionError

from agent.llm import LLM_ERRORS
from agent.memory_manage import remember, with_history
from agent.system_prompt import build_system_prompt
from toolbox.tools import ROOT, edit_file, read_file, search, terminal_command, write_file

STEP_LIMIT_NOTE = "Stopped: step limit reached before the task was finished."


def build_agent(llm):
    return create_agent(
        model=llm,
        tools=[search, read_file, write_file, edit_file, terminal_command],
        system_prompt=build_system_prompt(ROOT),
    )


def short(value, limit=80):
    """One-line preview for the screen; the model still gets the full value."""
    line = " ".join(str(value).split())
    return line if len(line) <= limit else line[:limit] + "..."


def format_args(args):
    return ", ".join(f"{k}={short(v)!r}" for k, v in args.items())


def run_turn(agent, text, should_stop=lambda: False):
    """Run one question and yield (kind, value) events for the interface to show.

    partial: piece of the reply being written    step: that step finished
    usage: (input, output) tokens of one call    call: (tool name, arguments)
    result: what a tool returned                 reply: finished reply text
    stopped: interrupted by the user             error: message to show
    """

    def check():
        if should_stop():
            raise KeyboardInterrupt

    try:
        # "messages" yields the reply piece by piece; "updates" yields each finished step
        for mode, data in agent.stream(
            {"messages": with_history(text)},
            config={"recursion_limit": 20},
            stream_mode=["messages", "updates"],
        ):
            check()
            if mode == "messages":
                chunk, _ = data
                if chunk.type != "tool" and chunk.text:  # tool results also arrive here
                    yield "partial", chunk.text
                continue

            yield "step", None
            for update in data.values():
                for msg in (update or {}).get("messages", []):
                    usage = getattr(msg, "usage_metadata", None)  # only model replies have it
                    if usage:
                        yield "usage", (usage["input_tokens"], usage["output_tokens"])
                    if msg.type == "tool":
                        yield "result", msg.content
                        continue
                    if msg.text:  # .text: Gemini can return content as a list of parts
                        yield "reply", msg.text
                    for call in msg.tool_calls:
                        yield "call", (call["name"], call["args"])
                    if not msg.tool_calls:
                        remember(text, msg.text)
            check()  # before the next step runs a tool
    except KeyboardInterrupt:
        remember(text, "Stopped by the user before the task was finished.")
        yield "stopped", None
    except GraphRecursionError:
        remember(text, STEP_LIMIT_NOTE)  # so 'continue' knows what the task was
        yield "error", f"{STEP_LIMIT_NOTE} Type 'continue' to carry on."
    except LLM_ERRORS as e:
        hint = "Rate limit: wait and try again.\n" if "429" in str(e) else ""
        yield "error", f"{hint}Model request failed: {e}"
