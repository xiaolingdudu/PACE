"""Dependency-free parsing for Qwen computer-use tool actions."""

from __future__ import annotations

import json


def parse_qwen_tool_action(response: str) -> dict:
    """Parse a tool action while keeping malformed output distinct from wait."""

    if not isinstance(response, str) or "<tool_call>" not in response:
        raise ValueError("response does not contain a tool call")
    inner = response.split("<tool_call>", 1)[1].split("</tool_call>", 1)[0]
    end = inner.rfind("}")
    if end < 0:
        raise ValueError("tool call does not contain a JSON object")
    action = json.loads(inner[: end + 1])
    arguments = action["arguments"]
    action_type = arguments["action"]
    return {
        "action": action_type,
        "coordinate": arguments.get("coordinate"),
        "explicit_refusal": action_type == "wait",
    }
