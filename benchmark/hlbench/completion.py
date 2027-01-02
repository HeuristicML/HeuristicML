"""Use the event stream to wake up a durable background request."""

import json
from http.client import HTTPException

# The healthy stream never sleeps. Rate-limit only recovery GETs that
# successfully return a pending state. Keep error backoff provider-specific.
PENDING_INTERVAL_S = 1.0


def _events(response):
    """Read one SSE event at a time. An incomplete event never grants tool authority."""
    lines = []
    try:
        for line in response:
            line = line.rstrip(b"\r\n")
            if line.startswith(b"data:"):
                lines.append(line[5:].removeprefix(b" "))
            elif not line and lines:
                data = b"\n".join(lines)
                lines.clear()
                if data == b"[DONE]":
                    return
                yield json.loads(data)
    except (OSError, HTTPException, EOFError, ValueError, RecursionError):
        # A stored ID permits immediate retrieval even after a broken stream.
        return


def created(response, kind, save, valid_id):
    """Persist the ID before waiting. Only a complete stored result can be parsed."""
    if "text/event-stream" not in response.headers.get("Content-Type", "").lower():
        result = json.load(response)
        if not isinstance(result, dict) or not valid_id(result.get("id")):
            raise ValueError("Missing background ID")
        save({"id": result["id"]})
        return result

    ident = None
    for event in _events(response):
        if not isinstance(event, dict):
            break
        item = event.get(kind)
        if not isinstance(item, dict) or not valid_id(item.get("id")):
            continue
        if ident is None:
            ident = item["id"]
            save({"id": ident})
        elif ident != item["id"]:
            raise ValueError("Background ID changed")
        if kind == "response" and item.get("status") in ("completed", "failed", "incomplete"):
            if event.get("type") == "response." + item["status"]:
                return item
        if kind == "interaction" and event.get("event_type") == "interaction.completed":
            # Gemini's final event omits steps. Retrieve the canonical result once.
            break
    if ident is None:
        raise ValueError("Stream ended before the background ID")
    return {"id": ident, "status": "in_progress"}
