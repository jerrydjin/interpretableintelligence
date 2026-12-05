"""``ii lab-mcp``: the bench's agent tools as a Model Context Protocol server on stdio.

A thin proxy: Claude Code (or any MCP client) starts it, and each tool call goes to a running
``ii lab`` over HTTP (``/lab/v1/agent/call``), so the agent and the page share one model, one set of
pictures and one investigation. JSON-RPC 2.0, one message per line, tools only; no dependency beyond
the standard library.
"""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from typing import IO

from interpretableintelligence.lab.agent import RULES, TOOLS

PROTOCOL = "2025-06-18"
INSTRUCTIONS = (
    "Tools for the ii lab experiment bench: a Hugging Face image classifier running on this machine. "
    "Use them when the user asks what makes the model see something, what a neuron does, or to find and test neurons. "
    "Every call shows live on the bench page the user is watching. " + RULES
)


class LabClient:
    def __init__(self, url: str, timeout: float = 600) -> None:
        self.url = url.rstrip("/")
        self.timeout = timeout

    def call(self, tool: str, args: dict) -> tuple[dict, bool]:
        """``(result, is_error)``."""
        body = json.dumps({"tool": tool, "args": args}).encode()
        req = urllib.request.Request(f"{self.url}/lab/v1/agent/call", data=body, headers={"content-type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as res:
                return json.loads(res.read()), False
        except urllib.error.HTTPError as exc:
            try:
                err = json.loads(exc.read()).get("error", {})
                return {"error": err.get("message", str(exc))}, True
            except (ValueError, AttributeError):
                return {"error": str(exc)}, True
        except (urllib.error.URLError, OSError) as exc:
            return {"error": f"the bench is not running at {self.url} ({exc}); start it with `ii lab`"}, True


def handle(message: dict, client: LabClient) -> dict | None:
    """One JSON-RPC message in, its response out (``None`` for notifications)."""
    method = message.get("method")
    mid = message.get("id")
    if mid is None:
        return None  # a notification (initialized, cancelled, ...)
    if method == "initialize":
        asked = (message.get("params") or {}).get("protocolVersion")
        result = {
            "protocolVersion": asked if isinstance(asked, str) and asked else PROTOCOL,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "ii-lab", "version": "1"},
            "instructions": INSTRUCTIONS,
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        params = message.get("params") or {}
        out, is_error = client.call(str(params.get("name")), params.get("arguments") or {})
        result = {"content": [{"type": "text", "text": json.dumps(out, separators=(",", ":"))}], "isError": is_error}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"no method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def serve(url: str, stdin: IO[str] | None = None, stdout: IO[str] | None = None) -> None:
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    client = LabClient(url)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            reply: dict | None = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            reply = handle(message, client) if isinstance(message, dict) else None
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()
