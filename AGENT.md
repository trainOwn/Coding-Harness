# AGENT.md

Project notes for the coding agent. This file is added to the system prompt at startup, so keep it
short and correct: every line costs tokens on every model call.

## Project

A small terminal coding harness, built step by step to learn how harnesses work.
Python 3.12, LangChain `create_agent`, Textual. Runs on Windows, macOS and Linux.
Model provider: Groq, Gemini, a local Ollama model or any OpenAI-compatible URL, chosen at startup.

## Run and check

- Start: `python tui.py`, from the project folder (conda env `py312`).
- Check command rules: `python -m toolbox.command_guard` (prints `ok`).
- Check memory trimming: `python -m agent.memory_manage` (prints `ok`).
- Feature tests (no network): `python -m unittest -v tests.test_harness`. Add one test per new feature.
- Install: `pip install -r requirements.txt`.
- `.env` holds `GROQ_API_KEY`, `GEMINI_API_KEY`, `LLM_PROVIDER` (`groq`, `gemini`, `ollama` or `custom`), `CUSTOM_BASE_URL`, `CUSTOM_API_KEY`, `CUSTOM_MODEL` and optionally `OLLAMA_MODEL`, `OLLAMA_NUM_CTX`. Never read it.

## Files

| File | What it does |
|------|--------------|
| `tui.py` | Full-screen Textual interface |
| `agent/agent_turn.py` | Agent setup and the turn loop: streaming, memory, errors |
| `agent/llm.py` | Picks the provider; model names are in `MODELS` |
| `agent/ollama_tools.py` | Turns tool calls an Ollama model typed as text into real ones |
| `toolbox/tools.py` | Tools: `search`, `read_file`, `write_file`, `edit_file`, `terminal_command` |
| `toolbox/command_guard.py` | Decides per OS whether a command runs, asks, or asks with a warning |
| `agent/system_prompt.py` | Builds the system prompt: OS, rules, and this file |
| `agent/memory_manage.py` | Keeps the last 3 turns (question and final answer, no tool results) |

## How it behaves

- A turn stops after 20 graph steps (`recursion_limit` in `agent/agent_turn.py`).
- File tools work only inside the project folder and refuse `.env*` files.
- `write_file` and `edit_file` always ask the user first.
- Commands: a short read-only list runs without asking; everything else asks; delete, move and
  overwrite commands ask with a warning. The guard reads command text; it is not a sandbox.

## Conventions

- Build one small feature at a time, and only what was asked.
- Keep the code simple: standard library first, no new dependency without asking.
- Put a distinct concern in its own file.
- It must work on all three operating systems: use `pathlib`, no hard-coded paths or shell commands.
- When adding a tool: return errors as text, add it to the list in `agent/agent_turn.py`, to the
  unknown-argument loop at the end of `toolbox/tools.py`, and to `agent/system_prompt.py`.
- When changing command rules, add a case to `toolbox/command_guard.py` and run
  `python -m toolbox.command_guard`.
