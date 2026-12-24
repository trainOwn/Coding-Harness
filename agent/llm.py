"""Pick the model provider at startup and make sure its API key is set."""
import os
from pathlib import Path
from urllib.parse import urlsplit

import groq
import httpx
import ollama
import openai
from dotenv import set_key
from google.genai.errors import APIError as GeminiAPIError
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from agent.ollama_tools import OllamaWithTextCalls

# for ollama and custom the model is picked from what is installed, see choose_ollama_model
MODELS = {"groq": "openai/gpt-oss-120b", "gemini": "gemini-3.8-flash", "ollama": "local models",
          "custom": "any OpenAI-compatible URL"}
DEFAULT_URL = "http://127.0.0.1:9655"  # offered when CUSTOM_BASE_URL is not set
# the first name is where a pasted key is stored
KEYS = {"groq": ["GROQ_API_KEY"], "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"], "ollama": [], "custom": []}  # custom: see custom_server

# everything a model request can raise, for any provider
# (ConnectionError: the Ollama server is not running)
LLM_ERRORS = (
    groq.APIError, ChatGoogleGenerativeAIError, GeminiAPIError, httpx.HTTPError,
    ollama.ResponseError, ConnectionError, openai.APIError,
)


def _pick(console, labels: dict, default: str) -> str:
    """Numbered menu over the keys of labels; Enter picks default."""
    names = list(labels)
    for number, name in enumerate(names, 1):
        console.print(f"  {number}. {name}{labels[name]}", markup=False, highlight=False)
    while True:
        typed = console.input(f"Number or name (Enter = {default}): ").strip()
        answer = typed or default
        for name in names:
            if name.lower() == answer.lower():  # model names may have capitals
                return name
        if answer.isdigit() and 1 <= int(answer) <= len(names):
            return names[int(answer) - 1]
        console.print("Not one of the choices.", style="red")


def choose_provider(console) -> str:
    """Show a menu. Enter picks LLM_PROVIDER from .env, or the first entry."""
    default = os.getenv("LLM_PROVIDER", "").strip().lower()
    if default not in MODELS:
        default = next(iter(MODELS))
    console.print("\nChoose a model provider:")
    return _pick(console, {name: f" ({model})" for name, model in MODELS.items()}, default)


def choose_ollama_model(console) -> str:
    """OLLAMA_MODEL if set, else pick among installed models that can call tools."""
    wanted = os.getenv("OLLAMA_MODEL", "").strip()
    if wanted:
        return wanted
    try:
        installed = [m.model for m in ollama.list().models]
    except (ConnectionError, ollama.ResponseError, httpx.HTTPError) as e:
        raise SystemExit(f"Cannot reach Ollama (is it running?): {e}")
    usable = []
    for name in installed:
        try:
            abilities = ollama.show(name).capabilities or []
        except (ollama.ResponseError, httpx.HTTPError):  # e.g. a retired cloud model
            continue
        if "tools" in abilities and "completion" in abilities:  # not embedding models
            usable.append(name)
    if not usable:
        raise SystemExit("No installed Ollama model can call tools. Try: ollama pull qwen3:4b")
    if len(usable) == 1:
        return usable[0]
    console.print("\nChoose an Ollama model:")
    return _pick(console, dict.fromkeys(usable, ""), usable[0])


def ensure_key(provider: str, console, env_file: Path) -> None:
    """Ask for the API key if it is not set, and offer to save it."""
    keys = KEYS[provider]
    if not keys or any(os.getenv(k, "").strip() for k in keys):
        return
    console.print(f"{keys[0]} is not set.", style="yellow", markup=False)
    key = ""
    while not key:  # password=True keeps the key off the screen
        key = console.input(f"Paste your {provider} API key (hidden) and press Enter: ", password=True).strip()
    os.environ[keys[0]] = key
    if console.input(f"Save it to {env_file.name} for next time? (y/N): ").strip().lower() == "y":
        set_key(env_file, keys[0], key)
        console.print(f"Saved to {env_file}", style="dim", markup=False, highlight=False)


def custom_server(console, env_file: Path) -> tuple[str, str]:
    """(base URL, API key) of the OpenAI-compatible server; asked for if no URL is set."""
    url = os.getenv("CUSTOM_BASE_URL", "").strip()
    key = os.getenv("CUSTOM_API_KEY", "").strip()
    if not url:
        url = console.input(f"Server URL (Enter = {DEFAULT_URL}): ").strip() or DEFAULT_URL
        if not key:
            key = console.input("API key (hidden, Enter if the server needs none): ", password=True).strip()
        if console.input(f"Save to {env_file.name} for next time? (y/N): ").strip().lower() == "y":
            set_key(env_file, "CUSTOM_BASE_URL", url)
            if key:
                set_key(env_file, "CUSTOM_API_KEY", key)
    url = url.rstrip("/")
    if not urlsplit(url).path:  # a bare host:port means the usual /v1
        url += "/v1"
    return url, key or "none"  # the client insists on some key


def choose_custom_model(console, url: str, key: str) -> str:
    """CUSTOM_MODEL if set, else pick from the models the server lists."""
    wanted = os.getenv("CUSTOM_MODEL", "").strip()
    if wanted:
        return wanted
    try:
        names = [m.id for m in openai.OpenAI(base_url=url, api_key=key, timeout=20).models.list()]
    except openai.OpenAIError as e:
        raise SystemExit(f"Cannot list models at {url}: {e}\nCheck the URL and key, or set CUSTOM_MODEL.")
    if not names:
        raise SystemExit(f"{url} lists no models. Set CUSTOM_MODEL.")
    if len(names) == 1:
        return names[0]
    console.print("\nChoose a model:")
    return _pick(console, dict.fromkeys(names, ""), names[0])


def create_llm(console, env_file: Path):
    """Let the user pick a provider; return (model, "provider: model name")."""
    provider = choose_provider(console)
    ensure_key(provider, console, env_file)
    if provider == "custom":
        url, key = custom_server(console, env_file)
        name = choose_custom_model(console, url, key)
        # stream_usage: ask for token counts, which are off by default for other servers
        llm = ChatOpenAI(model=name, base_url=url, api_key=key, max_retries=5, stream_usage=True)
        return llm, f"{provider}: {name}"
    name = choose_ollama_model(console) if provider == "ollama" else MODELS[provider]
    # max_retries: the client waits and retries on rate limits
    if provider == "groq":
        llm = ChatGroq(model=name, temperature=0, max_retries=5)
    elif provider == "ollama":  # local; OLLAMA_HOST changes the server address
        # Ollama's default context is small and it silently drops what does not fit
        llm = OllamaWithTextCalls(model=name, temperature=0, num_ctx=int(os.getenv("OLLAMA_NUM_CTX") or 8192))
    else:  # reads GEMINI_API_KEY; Google advises keeping the default temperature
        llm = ChatGoogleGenerativeAI(model=name, max_retries=5)
    return llm, f"{provider}: {name}"
