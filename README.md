<div align="center">

#  Coding Harness

**A small, honest terminal coding agent — built step by step to learn how coding harnesses really work.**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-powered-1C3C3C?logo=langchain&logoColor=white)](https://python.langchain.com/)
[![Textual](https://img.shields.io/badge/UI-Textual-8A2BE2)](https://github.com/Textualize/textual)
[![Platform](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)](#)

</div>

---

## ✨ What is this?

A terminal coding agent that chats with you, searches and reads your project, edits files, and runs commands — **and always asks before it changes anything**.

It is a learning project. The safety checks reduce mistakes but are **not a sandbox**. Read every command before you approve it.

```text
> In which file is classify defined?
● search(pattern='def classify')
  ⎿ toolbox/command_guard.py:101: def classify(command: str, root: Path, ...
classify is defined in toolbox/command_guard.py at line 101.
tokens: 3465 in + 82 out, 2 model call(s)
```

---

##  Features

-  **Full-screen terminal interface** — replies stream as they are written
-  **Project search** — regex search and line-range reading for large files
- ✏️ **Targeted file edits** — shown as a diff for approval
- ️ **Command guard** — separate rules for Windows, macOS and Linux
-  **Project instructions** — loaded from `AGENT.md`
-  **Short-term memory** — last 3 turns, to keep requests small
-  **Token usage** — per turn and per session
- ⏹️ **Esc** — stops the current task without closing the app

---

## ⚡ Quick Start

**Requirements:** Python 3.12 and an API key for [Groq](https://console.groq.com/keys) or [Gemini](https://aistudio.google.com/apikey), or a running Ollama with a tool-calling model (no key).

```bash
git clone https://github.com/trainOwn/coding-harness.git
cd coding-harness
```

<details>
<summary> Create an environment with conda</summary>

```bash
conda create -n py312 python=3.12
conda activate py312
```

</details>

<details>
<summary> Create an environment with venv</summary>

```bash
python -m venv .venv
source .venv/bin/activate      # macOS and Linux
.venv\Scripts\activate         # Windows
```

</details>

```bash
pip install -r requirements.txt
python tui.py
```

At startup you choose a provider. If its API key is not set, you are asked to paste it (the input is hidden) and whether to save it to `.env`.

---

## ⚙️ Configuration

Settings are read from a `.env` file next to `tui.py`:

```ini
LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-key
# GEMINI_API_KEY=your-gemini-key
```

| Variable | Required | Meaning |
|----------|----------|---------|
| `LLM_PROVIDER` | No | Provider preselected in the startup menu: `groq`, `gemini`, `ollama` or `custom` |
| `GROQ_API_KEY` | For Groq, or paste it at startup | Groq API key |
| `GEMINI_API_KEY` | For Gemini, or paste it at startup | Gemini API key (`GOOGLE_API_KEY` also works and takes priority) |
| `OLLAMA_MODEL` | No | Ollama model to use; skips the model menu |
| `OLLAMA_NUM_CTX` | No | Ollama context size, default `8192` |
| `OLLAMA_HOST` | No | Ollama server address, if not the local default |
| `CUSTOM_BASE_URL` | For `custom`, or enter it at startup | OpenAI-compatible server; `/v1` is added to a bare `host:port` |
| `CUSTOM_API_KEY` | If the server needs one | Its API key |
| `CUSTOM_MODEL` | No | Model to use; skips the model menu |

> ⚠️ `.env` is listed in `.gitignore`. Never commit it.

| Provider | Default model |
|----------|---------------|
| Groq | `openai/gpt-oss-120b` |
| Gemini | `gemini-3.8-flash` |
| Ollama | you pick from installed models that report tool support |
| Custom | you pick from the server's model list (must support tool calls) |

To use another Groq or Gemini model, edit `MODELS` in `agent/llm.py`.

---

##  Usage

The folder you start in is the project the agent works on:

```bash
cd /path/to/your/project
python /path/to/coding-harness/tui.py
```

| Input | Effect |
|-------|--------|
| `exit` | Quit |
| `Enter` | Send |
| `Esc` or `Ctrl+C` while the agent works | Stop the current task |
| `Ctrl+C` when idle | Quit |
| `y` / `n` in an approval dialog | Allow or deny (`Enter` denies) |
| `continue` | Carry on after the step limit |

###  Project instructions

If the project folder contains an `AGENT.md`, it is added to the system prompt at startup (up to 8,000 characters). Use it for build commands, conventions and layout. It is sent with every model call, so keep it short.

---

## ️ Tools

| Tool | What it does | Asks first |
|------|--------------|------------|
| `search` | Regular-expression search across project files (up to 50 matches) | No |
| `read_file` | Reads a file or a line range (400 lines or 20,000 characters at a time) | No |
| `write_file` | Creates or replaces a file | Yes |
| `edit_file` | Replaces one exact piece of text | Yes |
| `terminal_command` | Runs a shell command, 60-second timeout | Depends on the command |

Commands run in `cmd.exe` on Windows and `/bin/sh` on macOS and Linux.

---

##  Safety Model

**File tools** work only inside the project folder and refuse files whose names start with `.env`.

**Commands** fall into three groups:

| Group | Windows | macOS and Linux |
|-------|---------|-----------------|
| Runs without asking | `dir`, `tree`, `where`, `findstr` | `ls`, `pwd`, `which`, `tree`, `find`, `grep`, `wc` |
| Asks with a warning | `del`, `move`, `copy`, `> file`, ... | `rm`, `mv`, `cp`, `chmod`, `sudo`, `> file`, ... |
| Asks | everything else | everything else |

Read-only `git` commands (`git status`, `git diff`, `git log --oneline`, `git branch`) also run without asking.

### ⚠️ Limits of these checks

- An approved command has your full user permissions. `python -c "..."` can delete files and shows no warning.
- File contents, search results and command output are **sent to your model provider**. Check its data policy before using private code, especially on a free tier.
- An `AGENT.md` in someone else's project becomes instructions to the agent. Read it first.

> For real isolation, run the harness in a container or virtual machine.

---

##  How It Works

```text
you ─► tui.py ─► agent loop ─► model
                    ▲    │ tool call
                    │    ▼
                    └── tools.py ─► command_guard.py
```

1. The interface sends your message, with the last 3 turns, to the agent.
2. The model replies, or asks to run a tool.
3. The harness runs the tool, asking you first when needed, and returns the result to the model.
4. This repeats until the model answers, or the turn reaches 20 steps.

The model keeps no state. Memory is what the harness sends again: past questions and final answers, without old tool results, so the agent re-reads files when it needs them.

---

##  Project Layout

```text
.
├── tui.py                   # Full-screen interface, the entry point
├── agent/
│   ├── agent_turn.py        # The agent and one turn of it
│   ├── llm.py               # Model provider selection
│   ├── ollama_tools.py      # Converts tool calls typed as text by Ollama models
│   ├── system_prompt.py     # System prompt: OS, rules and AGENT.md
│   └── memory_manage.py     # Short-term memory
├── toolbox/
│   ├── tools.py             # The five tools and approval prompts
│   └── command_guard.py     # Command classification per OS
├── tests/
│   └── test_harness.py      # Feature tests
├── AGENT.md                 # Instructions for the agent about this project
└── requirements.txt         # Python dependencies
```

---

##  Development

Run the feature tests (no API key or network needed):

```bash
python -m unittest -v tests.test_harness
```

Two modules also have their own checks. Each prints `ok`:

```bash
python -m toolbox.command_guard
python -m agent.memory_manage
```

**Adding a tool:** write it in `toolbox/tools.py` with `@tool` and return errors as text. Add it to the unknown-argument loop at the end of that file, to the `tools` list in `agent/agent_turn.py`, and to `agent/system_prompt.py`.

**Changing command rules:** add a case at the bottom of `toolbox/command_guard.py` and run
`python -m toolbox.command_guard`.

> **Platform status:** developed and used on Windows. The command rules are also checked on Ubuntu. The full application has not been tested on Linux or macOS.

---

##  Troubleshooting

| Problem | What to do |
|---------|------------|
| A saved API key is wrong | Edit or delete its line in `.env` next to `tui.py`, then restart |
| `429` or "Rate limit" | Wait and retry, ask for smaller tasks, or switch `LLM_PROVIDER` |
| Ollama prints tool-call JSON instead of doing it | The JSON was mixed with other text; ask again or pick another model |
| "step limit reached" | Type `continue`, or raise `recursion_limit` in `agent/agent_turn.py` |
| Stopping takes a few seconds | It applies once the current request or tool finishes |

---

##  License

No license file yet, so default copyright applies.

<div align="center">

**Built for learning. Use with care.**

</div>
