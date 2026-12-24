"""One test per harness feature. Run: python -m unittest -v tests.test_harness

No network and no real .env: the model is faked, and file tools work in a temporary folder.
"""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
from dotenv import dotenv_values
from langchain_core.language_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from textual.widgets import Input, Markdown

import tui
from agent import llm, memory_manage, system_prompt
from agent.agent_turn import build_agent, run_turn
from agent.ollama_tools import OllamaWithTextCalls
from toolbox import command_guard, tools

HARNESS = Path(__file__).resolve().parent.parent
USAGE = {"input_tokens": 100, "output_tokens": 7, "total_tokens": 107}


class FakeModel(BaseChatModel):
    """Plays back a script: a string is a reply, a dict is a tool call, an exception is raised."""

    script: list
    seen: list = []  # the messages of every request

    @property
    def _llm_type(self):
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _next(self, messages):
        self.seen.append(messages)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        item = self._next(messages)
        calls = [{**item, "id": "call"}] if isinstance(item, dict) else []
        message = AIMessage("" if calls else item, tool_calls=calls, usage_metadata=USAGE)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        message = self._generate(messages).generations[0].message
        pieces = message.content.split(" ") if message.content else [""]
        for number, piece in enumerate(pieces):
            last = number == len(pieces) - 1
            chunk = AIMessageChunk(
                content=piece if last else piece + " ",
                tool_calls=message.tool_calls if last else [],
                usage_metadata=USAGE if last else None,
            )
            if run_manager:
                run_manager.on_llm_new_token(chunk.content, chunk=ChatGenerationChunk(message=chunk))
            yield ChatGenerationChunk(message=chunk)


class TurnTests(unittest.TestCase):
    """Features of one turn (agent_turn.run_turn), which the interface displays."""

    def setUp(self):
        memory_manage._history.clear()

    def turns(self, script, *typed):
        """Run one turn per line. Returns (events, fake model)."""
        model = FakeModel(script=list(script), seen=[])
        agent = build_agent(model)
        return [event for text in typed for event in run_turn(agent, text)], model

    def test_reply_is_streamed_in_pieces(self):
        events, _ = self.turns(["one two three four"], "count")
        self.assertEqual([v for k, v in events if k == "partial"], ["one ", "two ", "three ", "four"])
        self.assertIn(("reply", "one two three four"), events)

    def test_memory_sends_only_the_last_three_turns(self):
        _, model = self.turns([f"a{i}" for i in range(5)], *[f"q{i}" for i in range(5)])
        sent = [m.content for m in model.seen[-1][1:]]  # [0] is the system prompt
        self.assertEqual(sent, ["q1", "a1", "q2", "a2", "q3", "a3", "q4"])

    def test_ctrl_c_stops_the_task_but_not_the_chat(self):
        events, _ = self.turns([KeyboardInterrupt(), "still here"], "long task", "hi")
        self.assertIn(("stopped", None), events)
        self.assertIn(("reply", "still here"), events)

    def test_rate_limit_error_does_not_crash(self):
        events, _ = self.turns([httpx.HTTPError("429 Too Many Requests"), "recovered"], "a", "b")
        self.assertTrue(any(k == "error" and "Rate limit" in v for k, v in events))
        self.assertIn(("reply", "recovered"), events)

    def test_step_limit_does_not_crash(self):
        call = {"name": "search", "args": {"pattern": "zzz", "path_glob": "tui.py"}}
        events, _ = self.turns([call] * 30, "loop forever")
        self.assertTrue(any(k == "error" and "step limit reached" in v for k, v in events))


class TuiTests(unittest.IsolatedAsyncioTestCase):
    """The full-screen interface, driven by Textual's test pilot."""

    def setUp(self):
        memory_manage._history.clear()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        patcher = mock.patch.object(tools, "ROOT", self.root)
        patcher.start()
        self.addCleanup(patcher.stop)

    def app(self, *script):
        return tui.HarnessApp(build_agent(FakeModel(script=list(script), seen=[])), "fake: model")

    async def send(self, app, pilot, text):
        app.query_one(Input).value = text
        await pilot.press("enter")

    async def wait_for(self, pilot, condition):
        for _ in range(200):
            if condition():
                return
            await pilot.pause(0.05)
        self.fail("timed out")

    def screen_text(self, app):
        return "\n".join(str(w.render()) for w in app.screen_stack[0].query("#log Static"))

    async def test_tui_shows_tool_calls_and_the_reply(self):
        app = self.app({"name": "search", "args": {"pattern": "x"}}, "all done")
        async with app.run_test() as pilot:
            await self.send(app, pilot, "look around")
            await self.wait_for(pilot, lambda: not app.busy)
            text = self.screen_text(app)
            self.assertIn("> look around", text)
            self.assertIn("search(pattern='x')", text)
            self.assertIn("No matches.", text)
            self.assertEqual(app.query_one(Markdown).source, "all done")
            self.assertEqual(app.session_tokens, 214)
            self.assertIn("tokens: 200 in + 14 out, 2 model call(s)", self.screen_text(app))
            await self.send(app, pilot, "")
            self.assertFalse(app.busy)

    async def test_tui_approval_dialog_allows_and_denies(self):
        write = lambda name: {"name": "write_file", "args": {"path": name, "content": "hi"}}
        app = self.app(write("no.txt"), "ok", write("yes.txt"), "ok")
        async with app.run_test() as pilot:
            for key in ("n", "y"):
                await self.send(app, pilot, "write it")
                await self.wait_for(pilot, lambda: isinstance(app.screen, tui.Approval))
                await pilot.press(key)
                await self.wait_for(pilot, lambda: not app.busy)
        self.assertFalse((self.root / "no.txt").exists())
        self.assertTrue((self.root / "yes.txt").exists())

    async def test_tui_escape_stops_the_task(self):
        app = self.app({"name": "write_file", "args": {"path": "a.txt", "content": "hi"}}, "never sent")
        async with app.run_test() as pilot:
            await self.send(app, pilot, "write it")
            await self.wait_for(pilot, lambda: isinstance(app.screen, tui.Approval))
            await pilot.press("escape")
            await self.wait_for(pilot, lambda: not app.busy)
            self.assertIn("Stopped by you.", self.screen_text(app))
            self.assertFalse(app.query(Markdown))
        self.assertFalse((self.root / "a.txt").exists())


class ToolTests(unittest.TestCase):
    """The tools, inside a temporary project folder. Approval is answered by self.approve."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        for target in (mock.patch.object(tools, "ROOT", self.root),
                       mock.patch.object(tools, "_approve", return_value=True),
                       mock.patch.object(tools.console, "print")):
            started = target.start()
            self.addCleanup(target.stop)
            if target.attribute == "_approve":
                self.approve = started

    def put(self, name, text):
        (self.root / name).write_bytes(text.encode())

    def test_read_file(self):
        self.put("a.txt", "line1\nline2\n")
        self.assertEqual(tools.read_file.invoke({"path": "a.txt"}), "line1\nline2\n")

    def test_read_file_line_range(self):
        self.put("a.txt", "".join(f"row {i}\n" for i in range(1, 11)))
        out = tools.read_file.invoke({"path": "a.txt", "line_start": 4, "max_lines": 2})
        self.assertEqual(out, "[lines 4-5 of 10; continue with line_start=6]\nrow 4\nrow 5\n")

    def test_search(self):
        self.put("sample.py", "def hello():\n    pass\n")
        out = tools.search.invoke({"pattern": "def hello", "path_glob": "*.py"})
        self.assertEqual(out, "sample.py:1: def hello():")

    def test_write_file_needs_approval(self):
        args = {"path": "new.txt", "content": "hi"}
        self.approve.return_value = False
        self.assertIn("denied", tools.write_file.invoke(args))
        self.assertFalse((self.root / "new.txt").exists())
        self.approve.return_value = True
        tools.write_file.invoke(args)
        self.assertEqual((self.root / "new.txt").read_text(), "hi")

    def test_edit_file_changes_one_match_and_keeps_line_endings(self):
        self.put("a.txt", "one\r\ntwo\r\ntwo\r\n")
        twice = tools.edit_file.invoke({"path": "a.txt", "old_text": "two", "new_text": "x"})
        self.assertIn("found 2", twice)
        tools.edit_file.invoke({"path": "a.txt", "old_text": "one\ntwo", "new_text": "1\n2"})
        self.assertEqual((self.root / "a.txt").read_bytes(), b"1\r\n2\r\ntwo\r\n")

    def test_terminal_command_runs_safe_command_without_asking(self):
        self.put("visible.txt", "")
        command = "dir /b" if os.name == "nt" else "ls"
        self.assertIn("visible.txt", tools.terminal_command.invoke({"command": command}))
        self.approve.assert_not_called()

    def test_terminal_command_warns_before_delete(self):
        self.put("keep.txt", "")
        self.approve.return_value = False
        command = "del keep.txt" if os.name == "nt" else "rm keep.txt"
        self.assertIn("denied", tools.terminal_command.invoke({"command": command}))
        self.assertIn("WARNING", self.approve.call_args.args[1])
        self.assertTrue((self.root / "keep.txt").exists())

    def test_env_files_and_outside_paths_are_blocked(self):
        self.put(".env", "KEY=secret\n")
        self.assertIn("blocked", tools.read_file.invoke({"path": ".env"}))
        self.assertIn("outside", tools.read_file.invoke({"path": "../x.txt"}))
        self.assertEqual(tools.search.invoke({"pattern": "secret"}), "No matches.")

    def test_unexpected_tool_error_is_returned_not_raised(self):
        with mock.patch.object(tools, "classify", side_effect=RuntimeError("boom")):
            out = tools.terminal_command.invoke({"command": "dir"})
        self.assertEqual(out, "Error: RuntimeError: boom")
        with mock.patch.object(tools, "classify", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                tools.terminal_command.invoke({"command": "dir"})

    def test_unknown_tool_argument_is_rejected(self):
        with self.assertRaises(Exception):
            tools.read_file.invoke({"path": "a.txt", "start_line": 5})

    def test_read_file_missing_file(self):
        out = tools.read_file.invoke({"path": "missing.txt"})
        self.assertIn("Error", out)

    def test_edit_file_reports_missing_text(self):
        self.put("a.txt", "hello")
        out = tools.edit_file.invoke({"path": "a.txt", "old_text": "nope", "new_text": "x"})
        self.assertIn("found 0", out)
        self.assertEqual((self.root / "a.txt").read_text(), "hello")

    def test_search_rejects_bad_regex(self):
        out = tools.search.invoke({"pattern": "("})
        self.assertIn("bad regular expression", out)

    def test_terminal_command_reports_exit_code(self):
        command = "exit 1"
        self.approve.return_value = True
        out = tools.terminal_command.invoke({"command": command})
        self.assertIn("exit code 1", out)


class CommandGuardTests(unittest.TestCase):
    def check(self, expected, windows, posix):
        for system, commands in (("Windows", windows), ("Linux", posix), ("Darwin", posix)):
            for command in commands:
                with self.subTest(system=system, command=command):
                    self.assertEqual(command_guard.classify(command, HARNESS, system), expected)

    def test_safe_commands_are_allowed(self):
        self.check("allow", ["dir /b", "git status"], ["ls -la", "git status"])

    def test_other_commands_ask(self):
        self.check("ask", ["python x.py", "findstr KEY .env"], ["python x.py", "grep KEY .env"])

    def test_destructive_commands_are_flagged(self):
        self.check("danger", ["del x", "echo a > x"], ["rm x", "echo a > x"])


class MemoryTests(unittest.TestCase):
    """The trimming logic in memory_manage, tested directly."""

    def setUp(self):
        memory_manage._history.clear()

    def test_keeps_only_last_three_turns(self):
        for i in range(5):
            memory_manage.remember(f"q{i}", f"a{i}")
        contents = [m["content"] for m in memory_manage.with_history("new")]
        self.assertEqual(contents, ["q2", "a2", "q3", "a3", "q4", "a4", "new"])
        self.assertEqual(len(memory_manage._history), memory_manage.MAX_TURNS * 2)

    def test_with_history_does_not_modify_stored_turns(self):
        memory_manage.remember("q", "a")
        memory_manage.with_history("new")
        self.assertEqual(len(memory_manage._history), 2)


class PromptAndProviderTests(unittest.TestCase):
    def test_system_prompt_names_the_os(self):
        for system, words in (("Windows", "cmd.exe"), ("Darwin", "macOS"), ("Linux", "/bin/sh")):
            with self.subTest(system):
                self.assertIn(words, system_prompt.build_system_prompt(HARNESS, system))

    def test_agent_md_is_loaded_into_the_prompt(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "AGENT.md").write_text("Always use tabs.")
            self.assertIn("Always use tabs.", system_prompt.build_system_prompt(Path(folder)))

    def test_prompt_contains_the_safety_rules(self):
        prompt = system_prompt.build_system_prompt(HARNESS, "Windows")
        self.assertIn("The user approves writes and commands", prompt)
        self.assertIn("Never try to read .env files", prompt)

    def test_missing_agent_md_adds_no_notes(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertNotIn("<agent_md>", system_prompt.build_system_prompt(Path(folder)))

    def test_long_agent_md_is_cut(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "AGENT.md").write_text("x" * (system_prompt.MAX_NOTES + 100))
            prompt = system_prompt.build_system_prompt(Path(folder))
        self.assertIn("[AGENT.md was cut here", prompt)

    def test_models_cover_every_provider(self):
        for provider in ("groq", "gemini", "ollama", "custom"):
            self.assertIn(provider, llm.MODELS)
        self.assertTrue(llm.MODELS["groq"] and llm.MODELS["gemini"])

    def test_provider_menu(self):
        console = mock.Mock()
        console.input.side_effect = ["wrong", ""]  # asked again, then Enter = default
        with mock.patch.dict(os.environ, {"LLM_PROVIDER": "groq"}):
            self.assertEqual(llm.choose_provider(console), "groq")

    def test_missing_api_key_is_asked_and_saved(self):
        console = mock.Mock()
        console.input.side_effect = ["pasted-key", "y"]
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ):
            os.environ.pop("GROQ_API_KEY", None)
            env_file = Path(folder) / ".env"
            llm.ensure_key("groq", console, env_file)
            self.assertEqual(dotenv_values(env_file), {"GROQ_API_KEY": "pasted-key"})
        self.assertTrue(console.input.call_args_list[0].kwargs["password"])

    def test_ollama_needs_no_key_and_lists_only_tool_models(self):
        console = mock.Mock()
        console.input.return_value = ""  # Enter = first usable model
        abilities = {"embed": ["embedding", "tools"], "chat": ["completion"],
                     "a": ["completion", "tools"], "b": ["completion", "tools"]}
        installed = SimpleNamespace(models=[SimpleNamespace(model=name) for name in abilities])
        with mock.patch.dict(os.environ), \
                mock.patch("ollama.list", return_value=installed), \
                mock.patch("ollama.show", lambda name: SimpleNamespace(capabilities=abilities[name])):
            os.environ.pop("OLLAMA_MODEL", None)
            llm.ensure_key("ollama", console, Path("unused"))
            console.input.assert_not_called()
            self.assertEqual(llm.choose_ollama_model(console), "a")
            os.environ["OLLAMA_MODEL"] = "mine"
            self.assertEqual(llm.choose_ollama_model(console), "mine")

    def test_ollama_text_tool_call_becomes_a_real_one(self):
        def reply(*pieces):
            chunks = [ChatGenerationChunk(message=AIMessageChunk(content=p)) for p in pieces]
            with mock.patch.object(ChatOllama, "_stream", lambda *a, **k: iter(chunks)):
                return [c.message for c in OllamaWithTextCalls(model="m")._stream([], tools=["t"])]

        call = '{"name": "read_file", "arguments": {"path": "a.txt"}}'
        for text in (call, f"```json\n{call}\n```", f"<tool_call>\n{call}\n</tool_call>"):
            [message] = reply(text[:4], text[4:])
            self.assertEqual(message.content, "")
            self.assertEqual(message.tool_calls[0]["args"], {"path": "a.txt"})
        for text in ("Hello", "```python\nx = 1\n```", '{"a": 1}', call + " is an example"):
            messages = reply(text[:4], text[4:])
            self.assertEqual("".join(m.content for m in messages), text)
            self.assertFalse(any(m.tool_calls for m in messages))

    def test_ollama_unknown_tool_name_is_passed_through(self):
        def reply(text):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=text))
            with mock.patch.object(ChatOllama, "_stream", lambda *a, **k: iter([chunk])):
                return [c.message for c in OllamaWithTextCalls(model="m")._stream([], tools=["t"])]

        call = '{"name": "made_up_tool", "arguments": {"x": 1}}'
        [message] = reply(call)
        self.assertEqual(message.tool_calls[0]["name"], "made_up_tool")
        self.assertEqual(message.tool_calls[0]["args"], {"x": 1})
        # not a valid tool-call shape: left as plain text
        messages = reply('{"name": "read_file"}')
        self.assertEqual("".join(m.content for m in messages), '{"name": "read_file"}')
        self.assertFalse(any(m.tool_calls for m in messages))

    def test_custom_url_provider(self):
        console = mock.Mock()
        console.input.side_effect = ["", "", "y", ""]  # default URL, no key, save, first model
        listed = [SimpleNamespace(id="Model-A"), SimpleNamespace(id="b")]
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ), \
                mock.patch("openai.OpenAI") as client:
            for name in ("CUSTOM_BASE_URL", "CUSTOM_API_KEY", "CUSTOM_MODEL"):
                os.environ.pop(name, None)
            client.return_value.models.list.return_value = listed
            env_file = Path(folder) / ".env"
            url, key = llm.custom_server(console, env_file)
            self.assertEqual((url, key), ("http://127.0.0.1:9655/v1", "none"))
            self.assertEqual(dotenv_values(env_file), {"CUSTOM_BASE_URL": llm.DEFAULT_URL})
            self.assertEqual(llm.choose_custom_model(console, url, key), "Model-A")
            os.environ["CUSTOM_BASE_URL"] = "https://example.com/api/v1/"
            self.assertEqual(llm.custom_server(console, env_file)[0], "https://example.com/api/v1")


if __name__ == "__main__":
    unittest.main()
