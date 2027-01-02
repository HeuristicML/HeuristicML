"""Registered API adapters and private credential lookup."""

import re
from importlib import import_module
from pathlib import Path

from .suite import RULES

# Only the trusted adapter registry chooses endpoints and credential names.
ADAPTERS = {
    "OpenAI": ("responses", "OPENAI_API_KEY"),
    "Anthropic": ("messages", "ANTHROPIC_API_KEY"),
    "Google DeepMind": ("interactions", "GEMINI_API_KEY"),
    "DeepSeek": ("chat_completions", "DEEPSEEK_API_KEY"),
    "MiniMax": ("chat_completions", "MINIMAX_API_KEY"),
    "Alibaba": ("chat_completions", "QWEN_API_KEY"),
}


def generate(profile, key, history, tools, limit, save, resume):
    """Only stored generations can be resumed. Never turn a poll into a fresh POST."""
    lab = profile["lab"]
    protocol, _ = ADAPTERS[lab]
    client = import_module("." + protocol, __package__)
    options = dict(model=profile["model"], effort=profile["effort"])
    if protocol == "chat_completions":
        options["lab"] = lab
    if protocol == "interactions":
        options["context_window"] = profile["context_window"]
    if protocol in ("responses", "interactions"):
        return client.generate(key, history, tools, limit, save, resume=resume, **options)
    if resume is not None:
        raise ValueError("Unexpected resume for a synchronous provider")
    return client.generate(key, history, tools, limit, **options)


def api_key(path, model):
    """Read only the requested key. Never include it in the campaign or job."""
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_mode & 0o077:
        raise ValueError("Provider credentials require a regular private mode 0600 file")
    _, key_name = ADAPTERS[RULES["models"][model]["lab"]]
    pattern = re.compile(rf"(?:export\s+)?{re.escape(key_name)}\s*=\s*(.*)")
    value = ""
    for row in path.read_text().splitlines():
        if match := pattern.fullmatch(row.strip()):
            value = match[1].strip().strip('"').strip("'")
    if not value:
        raise ValueError("Missing provider credentials")
    return value


def verified(model, reply):
    expected = RULES["models"][model]
    protocol, _ = ADAPTERS[expected["lab"]]
    name = reply.get("model", "") or ""
    suffix = r"(?:-\d{4}-?\d\d-?\d\d)?"
    raw = reply["raw"]
    if protocol == "responses":
        tier_ok = raw.get("tier") == "default"
    else:
        allowed = (
            (None, "standard", "default") if protocol == "chat_completions" else (None, "standard")
        )
        tier_ok = (
            raw.get("service_tier") in allowed
            and raw.get("inference_geo") in (None, "global")
            and raw.get("speed") in (None, "standard")
        )
    return bool(
        re.fullmatch(re.escape(expected["model"]) + suffix, name)
        and reply.get("effort") == expected["effort"]
        and tier_ok
    )
