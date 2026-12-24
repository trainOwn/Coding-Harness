"""Decide what happens to a shell command (cmd.exe on Windows, /bin/sh on macOS and Linux): "allow" (no prompt), "ask", or "danger" (ask with a warning).

Only "allow" skips the user, so it is a strict allowlist: anything unusual falls through to "ask".
This is a guardrail, not a sandbox: an approved `python x.py` can still do anything.
"""
import platform
import re
import shlex
from fnmatch import fnmatch
from pathlib import Path

SAFE_GIT = {"git status", "git status --short", "git diff", "git log --oneline", "git branch"}

# Delete / move / overwrite, matched where a command starts
_GIT = r"git\s+(?:rm|clean|restore|checkout|reset\s+--hard)\b"
WINDOWS_DANGEROUS = re.compile(
    r"""(?:^|[&|(\n]|\s(?:/c|/k|-c|-command)\s)[\s"'@]*"""
    r"""(?:(?:del|erase|rmdir|rd|rm|remove-item|move|mv|ren|rename|copy|cp|xcopy|robocopy"""
    r"""|format|diskpart|shutdown)(?![\w.-])|""" + _GIT + ")",
    re.IGNORECASE,
)
POSIX_DANGEROUS = re.compile(
    r"""(?:^|[;&|(`\n]|\s(?:-c|-exec|-execdir|sudo|xargs|env|nohup)\s)[\s"']*(?:/\S*/)?"""
    r"""(?:(?:rm|rmdir|unlink|shred|mv|cp|ln|dd|truncate|tee|chmod|chown|mkfs(?:\.\w+)?|diskutil"""
    r"""|shutdown|reboot|sudo)(?![\w.-])|""" + _GIT + r")"
    r"""|\s-delete\b|\b(?:sed|perl)\s+(?:\S+\s+)*?(?:-[a-zA-Z]*i|--in-place)""",
)
FIND_FLAGS = {"-name", "-iname", "-path", "-type", "-maxdepth", "-mindepth", "-size", "-mtime",
              "-newer", "-not", "-o", "-a", "-print"}


def _secret_names(root: Path) -> set[str]:
    return {".env"} | {f.name.lower() for f in root.rglob(".env*")}


def _may_be_secret(arg: str, root: Path) -> bool:
    """Could this file name or wildcard match a .env file?"""
    pattern = re.split(r"[\\/]", arg.lower())[-1].rstrip(". ").replace("?", "*")
    return any(fnmatch(s, pattern) or fnmatch(s + ".", pattern) for s in _secret_names(root))


def _safe_windows(command: str, root: Path) -> bool:
    """One read-only cmd.exe command that stays in the project and cannot read a .env file."""
    tokens = re.findall(r'(?:[^\s"]|"[^"]*")+', command)
    if not tokens or command.count('"') % 2:
        return False
    name, args = tokens[0].lower(), tokens[1:]
    if name not in {"dir", "tree", "where", "findstr"}:
        return False
    for arg in args:
        if name == "findstr" and re.fullmatch(r'/c:("[^"]*"|[^"]+)', arg, re.IGNORECASE):
            continue  # search text, not a file
        switch = r"/[snirvmlxbeo]+" if name == "findstr" else r"(/[a-z?](:[a-z-]*)?)+"
        if re.fullmatch(switch, arg, re.IGNORECASE):
            continue
        if re.fullmatch(r'"[^"]*"', arg):
            arg = arg[1:-1]
        # leftover quotes, drive letters, other folders, short names like ENV~1
        if any(c in arg for c in '":~') or ".." in arg or arg.startswith(("\\", "/")):
            return False
        if name == "findstr" and _may_be_secret(arg, root):  # it prints file contents
            return False
    return True


def _safe_posix(command: str, root: Path) -> bool:
    """The same for /bin/sh."""
    try:
        tokens = shlex.split(command)  # removes quotes as the shell does
    except ValueError:  # unbalanced quotes, also what a quoted "|" leaves after splitting
        return False
    if not tokens or tokens[0] not in {"ls", "pwd", "which", "tree", "find", "grep", "wc"}:
        return False
    name, args = tokens[0], tokens[1:]
    recursive = excludes_env = False
    for arg in args:
        if name == "grep" and arg == "--exclude=.env*":
            excludes_env = True
        elif name == "grep" and re.fullmatch(r"--(include|exclude|exclude-dir)=.+|--color(=\w+)?", arg):
            continue
        elif arg.startswith("-"):
            if name == "find":
                ok = arg in FIND_FLAGS  # not -delete, -exec, -fprint, ...
            elif name == "grep":
                ok = re.fullmatch(r"-[nilLwcvxEFhHosre]+|-[ABC]\d*", arg)  # not -f, -R
                recursive = recursive or bool(ok) and "r" in arg
            elif name == "tree":
                ok = re.fullmatch(r"-[adfLI]+", arg)  # not -o, which writes a file
            else:
                ok = re.fullmatch(r"-[A-Za-z0-9]+|--color(=\w+)?", arg)
            if not ok:
                return False
        elif arg.startswith(("/", "~")) or ".." in arg:  # outside the project
            return False
        elif name == "grep" and _may_be_secret(arg, root):  # it prints file contents
            return False
    # a recursive grep also reads hidden files, so .env must be excluded explicitly
    return excludes_env or not recursive


def classify(command: str, root: Path, system: str | None = None) -> str:
    windows = (system or platform.system()) == "Windows"
    if windows:
        quoted, discard = r'"[^"]*"', r"[12]?>\s*nul\b|2>&1"
        special = r"[&<>^%!,;=()\n\r]"  # chain, redirect, expand or split arguments
        is_safe, dangerous = _safe_windows, WINDOWS_DANGEROUS
    else:
        quoted, discard = r""""[^"]*"|'[^']*'""", r"[12]?>\s*/dev/null\b|2>&1"
        special = r"[&;<>`$\\(){}#\n\r]"
        is_safe, dangerous = _safe_posix, POSIX_DANGEROUS
    if not re.search(special, command):
        # pipes are fine when every part is safe on its own
        if " ".join(command.split()) in SAFE_GIT or all(
            is_safe(part.strip(), root) for part in command.split("|")
        ):
            return "allow"
    # output redirection overwrites files; discarding output is fine
    unquoted = re.sub(discard, "", re.sub(quoted, '""', command), flags=re.IGNORECASE)
    if ">" in unquoted or dangerous.search(command):
        return "danger"
    return "ask"


if __name__ == "__main__":
    windows = {
        "allow": [
            "dir", "dir /b /s *.py", "tree /f", "where python", "git status", "git diff",
            'findstr /s /n "def " *.py', 'findstr /n /c:"del x" tools.py', "dir /b | findstr py",
        ],
        "ask": [
            "python main.py", "pip install x", "git commit -m x", "type main.py", "mkdir x",
            "dir ..", "dir C:\\Users", "dir \\", "dir & python x.py", "dir | python x.py",
            "findstr KEY .env", "findstr /s KEY *", "findstr KEY *.*", "findstr KEY .e*",
            "findstr KEY .env?", "findstr KEY *.env.*", 'findstr KEY .e""nv', "findstr KEY x;.env",
            "findstr KEY ENV~1", "findstr /f:list.txt KEY", "git diff --no-index a .env",
        ],
        "danger": [
            "del main.py", "rm -rf .", "rmdir /s /q x", "move a b", "ren a b", "copy a b",
            "echo hi > main.py", "dir >> x.txt", "dir & del x", "cmd /c del x",
            'powershell -Command "Remove-Item x"', "git reset --hard", "git clean -fd",
        ],
    }
    posix = {
        "allow": [
            "ls", "ls -la", "pwd", "which python", "tree -L 2", "git status", 'find . -name "*.py"',
            "grep -n def main.py", 'grep -rn --exclude=.env* "def " .', "ls -R | grep py", "wc -l main.py",
        ],
        "ask": [
            "python main.py", "pip install x", "cat main.py", "mkdir x", "ls /etc", "ls ..", "ls ~",
            "ls; python x.py", "ls && python x.py", "ls $(python x.py)", "ls | python x.py",
            "grep KEY .env", 'grep KEY .e""nv', "grep KEY .*", "grep KEY *", "grep -r KEY .",
            "grep -R --exclude=.env* KEY .", "grep -f list main.py", 'grep x "|" ls .env',
            "find / -name x", "find . -exec python {} +", "find . -fprint out", "tree -o out",
        ],
        "danger": [
            "rm main.py", "rm -rf .", "/bin/rm x", "sudo apt install x", "mv a b", "cp a b",
            "echo hi > main.py", "ls >> x", "ls; rm x", "ls && rm x", "find . -delete",
            "find . -exec rm {} +", "ls | xargs rm", 'bash -c "rm x"', "sed -i s/a/b/ x",
            "chmod 777 x", "git reset --hard", "diskutil eraseDisk", "mkfs.ext4 /dev/sda",
        ],
    }
    bad = [(system, cmd, want, got)
           for system, table in (("Windows", windows), ("Linux", posix), ("Darwin", posix))
           for want, cmds in table.items() for cmd in cmds
           if (got := classify(cmd, Path.cwd(), system)) != want]
    assert not bad, bad
    print("ok")
