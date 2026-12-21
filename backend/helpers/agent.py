from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from backend.chat_schema import ChatMessage, ChatRequest, ChatResponse, ToolCallLog
from backend.helpers.router import get_tool_index
from backend.tooling import ToolSpec
from openai import BadRequestError, OpenAI
from pydantic import BaseModel

MAX_STEPS = 10
MAX_LOADED_TOOLS = 20
MAX_TOOL_RESULT_CHARS = 16000
SEARCH_TOOL_NAME = "search_tools"
DEFAULT_MODEL = "gpt-4.1-mini"

SEARCH_TOOLS_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": SEARCH_TOOL_NAME,
        "description": (
            "Search the full catalog of 191 workspace tools when you need a tool "
            "that is not currently loaded. Found tools are automatically added so "
            "you can call them on the next step."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What action or resource you need (e.g., 'delete drive file', 'create linear issue', 'get pull request diff').",
                },
                "service": {
                    "type": "string",
                    "description": "Optional service filter: gmail, googlecalendar, googledrive, slack, linear, github, or perplexity.",
                },
            },
            "required": ["query"],
        },
    },
}

_ENV_LOADED = False


def load_dotenv_if_present() -> None:
    """Load key=value pairs from the project's .env without overriding real env vars."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True

    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.is_file():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


def _create_client() -> tuple[OpenAI, str]:
    load_dotenv_if_present()
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to your environment or .env file."
        )
    base_url = os.environ.get("OPENAI_BASE_URL", "").strip() or None
    model = os.environ.get("OPENAI_MODEL", "").strip() or DEFAULT_MODEL
    kwargs: dict[str, Any] = {
        "api_key": api_key,
        "timeout": 30.0,
        "max_retries": 2,
    }
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs), model


def _compact_schema(obj: Any) -> Any:
    """Remove redundant JSON Schema 'title' keys to cut prompt token overhead."""
    if isinstance(obj, dict):
        return {k: _compact_schema(v) for k, v in obj.items() if k != "title"}
    if isinstance(obj, list):
        return [_compact_schema(v) for v in obj]
    return obj


def _to_chat_tool(spec: ToolSpec) -> dict[str, Any]:
    """Convert a ToolSpec into a compact OpenAI Chat Completions function schema."""
    parameters = _compact_schema(spec.args_model.model_json_schema())
    parameters.pop("description", None)
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": parameters,
        },
    }


def _clean_arguments(spec: ToolSpec, arguments: dict[str, Any]) -> dict[str, Any]:
    """Drop explicit nulls for optional fields that have non-null defaults."""
    cleaned: dict[str, Any] = {}
    for key, value in arguments.items():
        field = spec.args_model.model_fields.get(key)
        if value is None and field is not None and field.default is not None:
            continue
        cleaned[key] = value
    return cleaned


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return json.loads(json.dumps(value, default=str))


def _decode_base64_text(data: str) -> str | None:
    try:
        padded = data + "=" * (-len(data) % 4)
        return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace")
    except Exception:
        return None


def _enrich_for_model(payload: Any) -> Any:
    """Decode base64 text/plain bodies for the LLM only (keeps logged tool results raw)."""
    if isinstance(payload, dict):
        out = {k: _enrich_for_model(v) for k, v in payload.items()}
        body = out.get("body")
        if (
            out.get("mimeType") == "text/plain"
            and isinstance(body, dict)
            and isinstance(body.get("data"), str)
            and body["data"]
        ):
            decoded = _decode_base64_text(body["data"])
            if decoded is not None:
                out["decodedText"] = decoded
        return out
    if isinstance(payload, list):
        return [_enrich_for_model(item) for item in payload]
    return payload


def _serialize_for_model(payload: Any) -> str:
    text = json.dumps(_enrich_for_model(payload), default=str)
    if len(text) <= MAX_TOOL_RESULT_CHARS:
        return text
    return (
        text[:MAX_TOOL_RESULT_CHARS]
        + f"\n... [truncated, {len(text) - MAX_TOOL_RESULT_CHARS} more characters]"
    )


def _execute_tool(name: str, arguments: dict[str, Any]) -> tuple[Any, str | None]:
    """Run a registered mock tool and return (result, error)."""
    from backend.main import get_tool_spec

    try:
        spec = get_tool_spec(name)
    except KeyError:
        return None, f"Unknown tool: {name}"

    try:
        cleaned = _clean_arguments(spec, arguments)
        envelope = spec.invoke(**cleaned)
        dumped = envelope.model_dump(mode="json")
        result = dumped.get("result", dumped)
        return _to_jsonable(result), None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _build_system_prompt(service_summary: str) -> str:
    return (
        "You are a helpful assistant connected to mock workspace tools across these services:\n"
        f"{service_summary}\n\n"
        "Guidelines:\n"
        "- Only a relevant subset of tools is loaded right now. If you need a tool you don't see "
        f"(or a tool from another service), call `{SEARCH_TOOL_NAME}` to load it.\n"
        "- Always use tools to look up or change real workspace data. Never guess or invent "
        "emails, messages, files, calendar events, issues, PRs, or tool results.\n"
        "- Only call tools that are explicitly listed in your available tools (do not invent "
        "helper tools like `decode_base64`). Base64 email bodies are already decoded in `decodedText`.\n"
        "- When searching or listing Gmail emails, pass a sensible `max_results` (for example 10 or 20) "
        "because its default is 1.\n"
        "- Do not repeat the same search/list call with small keyword tweaks once a broad listing has "
        "already returned the full set of items.\n"
        "- For general listing requests like 'my Slack conversations', 'my emails', 'my Drive files', "
        "or 'my calendar', return what the workspace tool provides directly without asking who the user is.\n"
        "- If a request is genuinely ambiguous or missing a key detail before taking an action "
        "(for example, 'everyone on the project' without saying which project), ask a short clarifying "
        "question instead of guessing and making changes. For read-only lookups (like 'open GitHub PRs'), "
        "try listing/searching across the workspace first before asking.\n"
        "- If a requested file, email, channel, event, or issue does not exist, or if no tool exists to "
        "perform the requested action (for example, deleting a Drive file), check whether the item exists "
        "first when possible, and then explain honestly without claiming it succeeded.\n"
        "- Call only the tools you actually need. Once you have enough information, give a clear, concise answer."
    )


def _to_llm_messages(
    history: list[ChatMessage],
    system_prompt: str,
) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in history:
        if msg.role == "system":
            messages.append({"role": "system", "content": msg.content})
        elif msg.role == "tool":
            # Historical tool messages without tool_call_id are passed as plain context
            # so Chat Completions never rejects the request for missing tool_call_id.
            messages.append({"role": "assistant", "content": f"[Previous tool output] {msg.content}"})
        else:
            messages.append({"role": msg.role, "content": msg.content})
    return messages


def _parse_tool_args(raw_args: str | None) -> tuple[dict[str, Any], str | None]:
    if not raw_args or not raw_args.strip():
        return {}, None
    try:
        parsed = json.loads(raw_args)
    except json.JSONDecodeError as exc:
        return {}, f"Invalid JSON arguments: {exc}"
    if not isinstance(parsed, dict):
        return {}, f"Tool arguments must be a JSON object, got {type(parsed).__name__}."
    return parsed, None


def run_chat(request: ChatRequest) -> ChatResponse:
    """Orchestrate tool routing, multi-step tool calling, and final response generation."""
    client, model = _create_client()
    index = get_tool_index()

    loaded_names = index.select_initial_tools(request.messages, limit=10)
    loaded_set = set(loaded_names)
    system_prompt = _build_system_prompt(index.service_summary())
    llm_messages = _to_llm_messages(request.messages, system_prompt)
    tool_logs: list[ToolCallLog] = []

    def current_tool_schemas() -> list[dict[str, Any]]:
        schemas = [SEARCH_TOOLS_SCHEMA]
        for name in loaded_names:
            schemas.append(_to_chat_tool(index.specs[name]))
        return schemas

    final_reply = ""
    tool_use_failures = 0

    for _ in range(MAX_STEPS):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=llm_messages,
                tools=current_tool_schemas(),
                tool_choice="auto",
                temperature=0,
            )
        except BadRequestError as exc:
            # Some OpenAI-compatible providers return 400 when a model hallucinates
            # an unavailable tool name; nudge up to twice with the exact list of
            # available tools instead of failing or looping forever.
            if "tool_use_failed" not in str(exc) or tool_use_failures >= 2:
                raise
            tool_use_failures += 1
            available = ", ".join([SEARCH_TOOL_NAME] + loaded_names)
            llm_messages.append(
                {
                    "role": "system",
                    "content": (
                        f"Your previous tool call was rejected ({exc.message}). "
                        f"You may ONLY call one of these exact tool names: {available}. "
                        "If no tool can perform the action directly, check related read tools "
                        "or reply honestly in plain text."
                    ),
                }
            )
            continue
        assistant_msg = response.choices[0].message
        requested_calls = assistant_msg.tool_calls or []

        if not requested_calls:
            final_reply = (assistant_msg.content or "").strip()
            break

        # Record the assistant's tool-call turn before appending tool results.
        llm_messages.append(
            {
                "role": "assistant",
                "content": assistant_msg.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    for tc in requested_calls
                ],
            }
        )

        # Execute tool calls in order so in-memory mock state updates stay deterministic.
        for tc in requested_calls:
            tool_name = tc.function.name
            args, parse_error = _parse_tool_args(tc.function.arguments)

            if parse_error:
                if tool_name != SEARCH_TOOL_NAME:
                    tool_logs.append(
                        ToolCallLog(
                            name=tool_name,
                            arguments={},
                            result=None,
                            error=parse_error,
                        )
                    )
                llm_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps({"error": parse_error}),
                    }
                )
                continue

            if tool_name == SEARCH_TOOL_NAME:
                query = str(args.get("query", ""))
                service = args.get("service")
                found = index.search_tools(
                    query=query,
                    service=str(service) if service else None,
                    limit=6,
                )
                added: list[dict[str, str]] = []
                for name in found:
                    if name not in loaded_set and len(loaded_names) < MAX_LOADED_TOOLS:
                        loaded_names.append(name)
                        loaded_set.add(name)
                    added.append(
                        {
                            "name": name,
                            "service": index.specs[name].service,
                            "description": index.specs[name].description,
                        }
                    )
                llm_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps({"loaded_tools": added}),
                    }
                )
                continue

            result, error = _execute_tool(tool_name, args)
            tool_logs.append(
                ToolCallLog(
                    name=tool_name,
                    arguments=args,
                    result=result,
                    error=error,
                )
            )
            payload = {"error": error} if error is not None else result
            llm_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": _serialize_for_model(payload),
                }
            )
    else:
        ok_count = sum(1 for log in tool_logs if log.error is None)
        err_count = len(tool_logs) - ok_count
        final_reply = (
            f"I reached the maximum number of steps ({MAX_STEPS}) before finishing. "
            f"Completed {ok_count} tool call(s) with {err_count} error(s). "
            "Please ask a more specific follow-up and I can continue from here."
        )

    if not final_reply:
        final_reply = "I didn't receive a response text from the model. Please try again."

    updated_messages = list(request.messages) + [
        ChatMessage(role="assistant", content=final_reply)
    ]
    return ChatResponse(messages=updated_messages, tool_calls=tool_logs)
