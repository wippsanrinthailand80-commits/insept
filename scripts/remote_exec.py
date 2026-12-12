#!/usr/bin/env python3
"""Run Python on a provisioned Colab session over its Jupyter websocket.

Authenticates with the session runtime-proxy token (no Google OAuth needed).

Usage: python3 remote_exec.py SESSION_NAME script.py [args...]
   or: echo 'print(1)' | python3 remote_exec.py SESSION_NAME -
"""
import json
import sys
import uuid
from pathlib import Path

import websocket


def run(session_name: str, code: str, timeout: float = 600.0) -> None:
    sessions_path = Path.home() / ".config" / "colab-cli" / "sessions.json"
    s = json.loads(sessions_path.read_text())[session_name]
    url = s["url"].rstrip("/")
    tok = s["token"]

    req = websocket  # alias
    kernel = None
    # create a kernel
    import urllib.request
    http_req = urllib.request.Request(
        url + "/api/kernels", data=b"{}", method="POST",
        headers={"X-Colab-Runtime-Proxy-Token": tok, "Content-Type": "application/json"},
    )
    kernel = json.loads(urllib.request.urlopen(http_req, timeout=30).read())
    kid = kernel["id"]

    ws_url = (
        url.replace("https://", "wss://").replace("http://", "ws://")
        + f"/api/kernels/{kid}/channels?session_id={uuid.uuid4()}"
    )
    ws = websocket.create_connection(
        ws_url, header={"X-Colab-Runtime-Proxy-Token": tok}, timeout=timeout
    )

    mid = str(uuid.uuid4())
    hdr = {
        "username": "me", "session": str(uuid.uuid4()), "msg_id": mid,
        "msg_type": "execute_request", "version": "5.3",
    }
    content = {
        "code": code, "silent": False, "store_history": True,
        "user_expressions": {}, "allow_stdin": False, "stop_on_error": True,
    }
    ws.send(json.dumps({
        "header": hdr, "parent_header": {}, "metadata": {},
        "content": content, "channel": "shell", "buffers": [],
    }))

    try:
        while True:
            m = json.loads(ws.recv())
            mt = m.get("header", {}).get("msg_type", "")
            if m.get("parent_header", {}).get("msg_id") != mid:
                continue
            if mt == "stream":
                sys.stdout.write(m["content"].get("text", ""))
                sys.stdout.flush()
            elif mt in ("execute_result", "display_data"):
                sys.stdout.write(m["content"].get("data", {}).get("text/plain", "") + "\n")
                sys.stdout.flush()
            elif mt == "error":
                print("ERROR:", m["content"].get("ename"), m["content"].get("evalue"))
                print("\n".join(m["content"].get("traceback", []))[-3000:])
            elif mt == "execute_reply":
                break
    except (websocket.WebSocketConnectionClosedException, ConnectionError, TimeoutError):
        pass
    finally:
        try:
            ws.close()
        except Exception:
            pass


def main() -> None:
    name = sys.argv[1]
    src = sys.argv[2] if len(sys.argv) > 2 else "-"
    code = sys.stdin.read() if src == "-" else Path(src).read_text(encoding="utf-8")
    run(name, code)


if __name__ == "__main__":
    main()
