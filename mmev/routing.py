"""Prompt adapter for deciding whether an assistant has enough information to use a tool."""

import json

_GUIDANCE = """Decide the next action. First check if any available tool supports the exact operation requested. A related tool for the wrong operation cannot help. If no tool can help, say so, unless the request can be answered directly without a tool.
For a matching tool, check every required argument against the user's message. Ask for missing required information before calling. Never assume an identifier, date, location or other missing value. Optional arguments and arguments with defaults need not be provided. If the request supplies everything required, call the tool."""


def routing_context(available_tools, user_message):
    """Render tool definitions and required arguments as text, without invoking anything."""
    if not isinstance(user_message, str) or not user_message.strip():
        raise ValueError("Expected a user message")
    if available_tools is None or available_tools == "none":
        available_tools = []
    if not isinstance(available_tools, list):
        raise ValueError("Expected a list of tools")
    lines = [_GUIDANCE, "Available tools:" if available_tools else "No tools are available."]
    for item in available_tools:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except ValueError:
                lines.append(item)
                continue
        if not isinstance(item, dict):
            raise ValueError("Expected a tool definition")
        lines.append(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
        params = item.get("parameters")
        if isinstance(params, dict) and "required" in params:
            lines.append(
                "Required arguments: " + json.dumps(params["required"], ensure_ascii=False)
            )
    return "\n".join([*lines, "User message:", user_message])
