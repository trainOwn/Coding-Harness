import difflib
import functools
import os
import re
import subprocess
import threading
from fnmatch import fnmatch
from pathlib import Path

from langchain.tools import tool
from rich.console import Console

from toolbox.command_guard import classify

console = Console()
ROOT = Path.cwd().resolve()
MAX_CHARS = 20000  # most that one read returns
MAX_HITS = 50
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv"}
_ask_lock = threading.Lock()  # tools can run in parallel; ask one question at a time


def _resolve(path: str) -> Path:
    file = (ROOT / path).resolve()
    if not file.is_relative_to(ROOT):
        raise ValueError("Path outside project")
    if file.name.lower().startswith(".env"):
        raise ValueError("Access to .env files is blocked (they hold secrets)")
    return file


def _ask_console(action: str, warning: str) -> bool:
    if warning:
        console.print(f"\n{warning}", style="bold red", markup=False)
    console.print(f"\n{action}", style="yellow", markup=False)
    try:
        return console.input("Allow? (y/N): ").strip().lower() == "y"
    except (KeyboardInterrupt, EOFError):
        return False


approver = _ask_console  # the TUI replaces this with its own dialog


def _approve(action: str, warning: str = "") -> bool:
    with _ask_lock:
        return approver(action, warning)


# Tools return errors as text, so the model can react instead of the chat crashing.
@tool
def read_file(path: str, line_start: int = 1, max_lines: int = 400) -> str:
    """Read a text file within the current project. For large files, pass line_start to read further."""
    try:
        lines = _resolve(path).read_text(encoding="utf-8").splitlines(keepends=True)
    except (OSError, ValueError) as e:
        return f"Error: {e}"
    start = max(line_start, 1)
    if lines and start > len(lines):
        return f"Error: {path} has only {len(lines)} lines"
    part, size = [], 0
    for line in lines[start - 1 : start - 1 + max(max_lines, 1)]:
        if part and size + len(line) > MAX_CHARS:
            break
        part.append(line[:MAX_CHARS])
        size += len(line)
    text = "".join(part)
    end = start + len(part) - 1
    cut = any(len(line) > MAX_CHARS for line in lines[start - 1 : end])
    if start == 1 and end == len(lines) and not cut:
        return text  # whole file, nothing to explain
    note = f"[lines {start}-{end} of {len(lines)}"
    note += f"; continue with line_start={end + 1}" if end < len(lines) else ""
    note += "; an over-long line was cut" if cut else ""
    return f"{note}]\n{text}"


@tool
def search(pattern: str, path_glob: str = "*") -> str:
    """Search project files for a regular expression (ignores case). path_glob filters file names, e.g. *.py.
    Returns path:line: text. Use it to find code before reading it."""
    try:
        regex = re.compile(pattern, re.IGNORECASE)
    except re.error as e:
        return f"Error: bad regular expression: {e}"
    hits = []
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
        for name in sorted(files):
            if not fnmatch(name, path_glob):
                continue
            try:
                file = _resolve(str(Path(folder, name)))  # same rules as read_file
                if file.stat().st_size > 1_000_000:
                    continue
                lines = file.read_text(encoding="utf-8").splitlines()
            except (OSError, ValueError):  # binary, unreadable or blocked file
                continue
            rel = Path(folder, name).relative_to(ROOT).as_posix()
            for number, line in enumerate(lines, 1):
                if regex.search(line):
                    hits.append(f"{rel}:{number}: {line.strip()[:200]}")
                    if len(hits) == MAX_HITS:
                        return "\n".join(hits) + f"\n[stopped at {MAX_HITS} matches; narrow the search]"
    return "\n".join(hits) or "No matches."


@tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a text file within the current project. Content replaces the whole file."""
    try:
        file = _resolve(path)
        if not _approve(f"Write {str(file)!r}:\n{content}"):
            return "User denied the write."
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} characters to {path}"
    except (OSError, ValueError) as e:
        return f"Error: {e}"


@tool
def edit_file(path: str, old_text: str, new_text: str) -> str:
    """Replace one exact piece of text in an existing file. old_text must appear exactly once."""
    try:
        file = _resolve(path)
        # newline="" keeps the file's own line endings (CRLF or LF)
        with file.open(encoding="utf-8", newline="") as f:
            before = f.read()
        if "\r\n" in before:  # the model writes "\n"; match the file's style
            old_text = old_text.replace("\r\n", "\n").replace("\n", "\r\n")
            new_text = new_text.replace("\r\n", "\n").replace("\n", "\r\n")
        count = before.count(old_text) if old_text else 0
        if count != 1:
            return f"Error: old_text must appear exactly once, found {count}. Read the file and copy the text exactly."
        after = before.replace(old_text, new_text)
        diff = "\n".join(difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm=""))
        if not _approve(f"Edit {str(file)!r}:\n{diff}"):
            return "User denied the edit."
        with file.open("w", encoding="utf-8", newline="") as f:
            f.write(after)
        return f"Edited {path}"
    except (OSError, ValueError) as e:
        return f"Error: {e}"


@tool
def terminal_command(command: str) -> str:
    """Run a shell command in the project folder and return its output. The system prompt names the OS and shell."""
    verdict = classify(command, ROOT)
    warning = "WARNING: this command can delete, move or overwrite files." if verdict == "danger" else ""
    if verdict != "allow" and not _approve(f"Run command: {command!r}", warning):
        return "User denied the command."
    try:
        # ponytail: fixed 60s timeout, output returned only when the command ends
        r = subprocess.run(
            command, shell=True, cwd=ROOT, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, errors="replace", timeout=60,
            # otherwise cmd runs a findstr.bat in the project instead of the real findstr
            env={**os.environ, "NoDefaultCurrentDirectoryInExePath": "1"},
        )
    except subprocess.TimeoutExpired:
        return "Error: command timed out after 60s"
    return f"exit code {r.returncode}\n{(r.stdout + r.stderr)[-20000:]}"


def _never_crash(func):
    """Turn any unexpected error into text for the model. Ctrl+C is not an Exception, so it passes."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            return f"Error: {type(e).__name__}: {e}"
    return wrapper


# By default an unknown argument is silently dropped, and the model repeats the same call.
# Reject it instead, so the model sees the mistake and corrects it.
for _tool in (search, read_file, write_file, edit_file, terminal_command):
    _tool.args_schema.model_config["extra"] = "forbid"
    _tool.args_schema.model_rebuild(force=True)
    _tool.func = _never_crash(_tool.func)
