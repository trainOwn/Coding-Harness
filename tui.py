"""Full-screen interface in the style of Claude Code. Run: python tui.py"""
import threading
from pathlib import Path

from dotenv import load_dotenv
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Input, Markdown, Static

from agent.agent_turn import build_agent, format_args, run_turn, short
from agent.llm import create_llm
from toolbox import tools


def plain(content, classes="") -> Static:
    """Text from the model or a tool is shown as is, never read as markup."""
    return Static(Text(content), classes=classes)


class Approval(ModalScreen[bool]):
    """Yes/no dialog. No has the focus, so pressing Enter denies."""

    BINDINGS = [("y", "answer(True)", "Yes"), ("n", "answer(False)", "No"), ("escape", "stop", "Stop task")]

    def __init__(self, action: str, warning: str):
        super().__init__()
        self.action, self.warning = action, warning

    def compose(self) -> ComposeResult:
        with Vertical(id="dialog"):
            if self.warning:
                yield plain(self.warning, "error")
            with VerticalScroll(id="detail"):
                yield plain(self.action)
            with Horizontal(id="buttons"):
                yield Button("No (n)", id="no")
                yield Button("Yes (y)", id="yes")

    def on_mount(self):
        self.query_one("#no").focus()

    def on_button_pressed(self, event: Button.Pressed):
        self.dismiss(event.button.id == "yes")

    def action_answer(self, allowed: bool):
        self.dismiss(allowed)

    def action_stop(self):
        self.app.stop_requested.set()
        self.dismiss(False)


class HarnessApp(App):
    CSS = """
    #log { padding: 0 1; }
    #log > * { margin-bottom: 1; height: auto; }
    .user { color: $accent; text-style: bold; }
    .call { color: $secondary; margin-bottom: 0; }
    .dim { color: $text-muted; }
    .error { color: $error; text-style: bold; }
    #status { height: 1; padding: 0 1; color: $text-muted; }
    #prompt { border: round $accent; }
    Approval { align: center middle; }
    #dialog { width: 90%; height: auto; max-height: 80%; border: round $warning; padding: 1 2; background: $surface; }
    #detail { height: auto; max-height: 20; margin: 1 0; }
    #buttons { height: auto; }
    #buttons Button { margin-right: 2; }
    """
    BINDINGS = [
        Binding("escape", "stop", "Stop task"),
        Binding("ctrl+c", "interrupt", "Stop or quit", priority=True),
    ]

    def __init__(self, agent, model_label: str):
        super().__init__()
        self.agent, self.model_label = agent, model_label
        self.stop_requested = threading.Event()
        self.busy = False
        self.session_tokens = 0
        self.live = None  # the reply while it is being written
        self.partial = ""

    def compose(self) -> ComposeResult:
        yield VerticalScroll(id="log")
        yield Static(id="status")
        yield Input(placeholder="Ask about your code  (exit to quit)", id="prompt")

    def on_mount(self):
        self.previous_approver, tools.approver = tools.approver, self.ask
        self.add(plain(f"Coding harness\n{self.model_label}\n{tools.ROOT}", "dim"))
        self.set_status()
        self.query_one(Input).focus()

    def on_unmount(self):
        self.stop_requested.set()
        tools.approver = self.previous_approver

    def add(self, widget):
        log = self.query_one("#log", VerticalScroll)
        log.mount(widget)
        log.scroll_end(animate=False)
        return widget

    def set_status(self):
        state = "Working... Esc to stop" if self.busy else "Ready"
        self.query_one("#status", Static).update(
            Text(f"{state}  |  {self.model_label}  |  session: {self.session_tokens} tokens")
        )

    def on_input_submitted(self, event: Input.Submitted):
        text = event.value.strip()
        if text.lower() == "exit":
            self.exit()
        elif text and not self.busy:
            event.input.value = ""
            event.input.disabled = True
            self.busy = True
            self.stop_requested.clear()
            self.add(plain(f"> {text}", "user"))
            self.set_status()
            self.run_agent(text)

    @work(thread=True)
    def run_agent(self, text: str):
        calls = tokens_in = tokens_out = 0
        try:
            for kind, value in run_turn(self.agent, text, self.stop_requested.is_set):
                if kind == "usage":
                    calls, tokens_in, tokens_out = calls + 1, tokens_in + value[0], tokens_out + value[1]
                else:
                    self.call_from_thread(self.show, kind, value)
        except Exception as e:  # a bug must not close the whole screen
            self.call_from_thread(self.show, "error", f"{type(e).__name__}: {e}")
        self.call_from_thread(self.finish_turn, calls, tokens_in, tokens_out)

    def show(self, kind: str, value):
        log = self.query_one("#log", VerticalScroll)
        if kind == "partial":
            self.partial += value
            if self.live is None:
                self.live = self.add(plain(""))
            self.live.update(Text(self.partial))
            log.scroll_end(animate=False)
            return
        if self.live is not None:  # replaced by the formatted reply
            self.live.remove()
            self.live, self.partial = None, ""
        if kind == "reply":
            self.add(Markdown(value))
        elif kind == "call":
            self.add(plain(f"● {value[0]}({format_args(value[1])})", "call"))
        elif kind == "result":
            self.add(plain(f"  ⎿ {short(value)}", "dim"))
        elif kind == "stopped":
            self.add(plain("Stopped by you.", "error"))
        elif kind == "error":
            self.add(plain(value, "error"))

    def finish_turn(self, calls: int, tokens_in: int, tokens_out: int):
        if calls:
            self.session_tokens += tokens_in + tokens_out
            self.add(plain(f"tokens: {tokens_in} in + {tokens_out} out, {calls} model call(s)", "dim"))
        self.busy = False
        self.set_status()
        prompt = self.query_one(Input)
        prompt.disabled = False
        prompt.focus()

    def ask(self, action: str, warning: str) -> bool:
        """Called from a tool's thread: show the dialog and wait for the answer."""
        if self.stop_requested.is_set():
            return False
        answers, done = [], threading.Event()

        def answered(allowed):
            answers.append(allowed)
            done.set()

        self.call_from_thread(self.push_screen, Approval(action, warning), answered)
        while not done.wait(0.2):
            if not self.is_running:
                return False
        return bool(answers[0])

    def action_stop(self):
        if self.busy:
            self.stop_requested.set()

    def action_interrupt(self):
        if not self.busy:
            self.exit()
            return
        self.stop_requested.set()
        if isinstance(self.screen, Approval):
            self.screen.dismiss(False)


def main():
    env_file = Path(__file__).resolve().parent / ".env"
    load_dotenv(env_file)
    try:  # provider and key are asked in the normal terminal, before the screen opens
        llm, model_label = create_llm(tools.console, env_file)
    except (KeyboardInterrupt, EOFError):
        raise SystemExit("\nCancelled.")
    HarnessApp(build_agent(llm), model_label).run()


if __name__ == "__main__":
    main()
