"""Build the system prompt for the OS the harness is running on, plus the project's AGENT.md."""
import platform
from pathlib import Path

MAX_NOTES = 8000  # AGENT.md is sent with every model call

PROMPT = """\
You are a coding assistant working inside the user's project folder.
Operating system: {os}. terminal_command runs in {shell}. {hint}

Tools:
- search: find text or code in project files; gives file names and line numbers.
- read_file: read a file, or part of it with line_start and max_lines. Use paths relative to the project folder.
- write_file: create a new file, or replace a file's WHOLE content.
- edit_file: change part of an existing file. Prefer it over write_file for existing files.
- terminal_command: run a shell command.

How to work:
- Look before you answer: read the relevant files instead of guessing. Search first to find the right file and lines, then read only that part of a large file.
- You only remember past questions and answers, not file contents. Read a file again before changing it.
- For edit_file, copy old_text exactly from the file, with enough surrounding lines to be unique.
- A [lines x-y of N] header means you saw only part of the file. Never use write_file on it; you would delete the rest.
- Make only the change the user asked for.
- Prefer edit_file and write_file over commands for changing files. Delete or move files only when the user asked for it.
- The user approves writes and commands. If one is denied, do not retry it; ask what they want instead.
- Never try to read .env files.

Answer briefly. Say what you changed, and never claim something works unless you ran it.
"""


def _os_facts(system: str) -> dict:
    if system == "Windows":
        return {"os": "Windows", "shell": "cmd.exe",
                "hint": "Use Windows commands such as `dir` and `findstr`, not Unix ones."}
    name = {"Darwin": "macOS"}.get(system, system)
    tools = "BSD versions of the usual tools" if system == "Darwin" else "GNU tools"
    return {"os": name, "shell": "/bin/sh",
            "hint": f"Use POSIX commands such as `ls`, `find` and `grep` ({tools})."}


def load_notes(root: Path) -> str:
    """AGENT.md from the project folder, or "" when there is none."""
    file = (root / "AGENT.md").resolve()
    if file.parent != root.resolve() or not file.is_file():  # no link leading elsewhere
        return ""
    text = file.read_text(encoding="utf-8", errors="replace")
    if len(text) > MAX_NOTES:
        text = text[:MAX_NOTES] + "\n[AGENT.md was cut here; read the file for the rest]"
    return text


def build_system_prompt(root: Path, system: str | None = None) -> str:
    prompt = PROMPT.format(**_os_facts(system or platform.system()))
    notes = load_notes(root)
    if notes:
        prompt += f"\nProject notes from AGENT.md:\n<agent_md>\n{notes}\n</agent_md>\n"
    return prompt
