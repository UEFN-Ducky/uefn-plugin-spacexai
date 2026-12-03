"""SpaceXAI gateway — Grok API provider + Grok Build coding agent."""

from __future__ import annotations

from pathlib import Path
from typing import Any

_INSTALL_HELP = (
    "Press Log in under SpaceXAI: Ducky installs Grok Build and opens the sign-in in your "
    "browser. Or save a SpaceXAI API key."
)


def _fetch_models(api_key: str, **kw: Any) -> Any:
    from .model_fetch import fetch_models

    return fetch_models(api_key, verify=bool(kw.get("verify", False)))


def _fetch_usage(api_key: str, **kw: Any) -> Any:
    from .usage import fetch_usage

    return fetch_usage(api_key, model=str(kw.get("model") or ""))


def _skills_dir() -> str:
    return str(Path.home() / ".grok" / "skills")


def _thinking_env(effort: str) -> dict[str, str]:
    value = (effort or "").strip().lower()
    if value not in {"low", "medium", "high"}:
        return {}
    return {"DUCKY_GROK_REASONING_EFFORT": value}


def _normalize_model(model: str) -> str:
    return (model or "").strip() or "default"


def _resolve_api_fallback(model_id: str) -> tuple[str, str] | None:
    try:
        from backend.plugin_api import has_key
    except ImportError:  # app older than backend.plugin_api
        from backend.agent.secrets import has_key

    if not has_key("spacexai"):
        return None
    mid = (model_id or "").strip()
    if not mid or mid.lower() in {"default", "auto"}:
        mid = "grok-4.5"
    return "spacexai", mid


def register(api) -> None:
    from . import grok_build_adapter as gba
    from .grok_build_adapter import GrokBuildAdapter
    from .model_fetch import clear_model_cache
    from .spacexai_provider import SpaceXAIProvider

    api.register_llm_provider(
        "spacexai",
        factory=lambda api_key, model, **kw: SpaceXAIProvider(api_key, model, **kw),
        fetch_models=_fetch_models,
        fetch_usage=_fetch_usage,
        test_key_model="grok-4.5",
        tool_schema="openai",
        clear_model_cache=clear_model_cache,
        shows_thinking_effort=True,
        is_quota_error=gba.is_limit_error,
    )
    api.register_coding_agent(
        "grok_build",
        factory=lambda: GrokBuildAdapter(),
        resolve_api_fallback=_resolve_api_fallback,
        aliases=["grok", "grok_cli"],
        skills_dir=_skills_dir,
        native_skills=True,
        thinking_env=_thinking_env,
        normalize_model=_normalize_model,
        settings_defaults={
            "enabled": True,
            "cli_path": "",
            "default_args": "",
        },
        install_help=_INSTALL_HELP,
        token_provider="spacexai",
        shows_thinking_effort=True,
        account_env=gba.account_env,
        account_login=gba.account_login,
        account_browser_login=gba.account_browser_login,
        account_status=gba.account_status,
        account_logout=gba.account_logout,
        is_limit_error=gba.is_limit_error,
    )
    from . import graph_nodes

    graph_nodes.register_nodes(api)
    api.log("SpaceXAI gateway contribution active (Providers + Grok Build)")
