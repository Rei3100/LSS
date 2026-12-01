"""Small synchronous DevTools Protocol client for the isolated WebView."""

import base64
import json
import socket
import time
from urllib.request import ProxyHandler, build_opener


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def wait_for(predicate, description, timeout=12, interval=0.1):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(min(interval, max(0, deadline - time.monotonic())))
    raise TimeoutError(description)


def connect(port, process):
    import websocket

    opener = build_opener(ProxyHandler({}))

    def find_page():
        if process.exited():
            raise RuntimeError("App exited before DevTools connected")
        try:
            with opener.open(f"http://127.0.0.1:{port}/json/list", timeout=1) as response:
                targets = json.load(response)
        except OSError:
            return None
        for target in targets:
            app_origins = ("http://tauri.localhost/", "https://tauri.localhost/", "tauri://localhost/")
            if target.get("type") == "page" and target.get("url", "").startswith(app_origins):
                try:
                    return Page(f"ws://127.0.0.1:{port}/devtools/page/{target['id']}")
                except (OSError, websocket.WebSocketException):
                    return None
        return None

    return wait_for(find_page, "Packaged app DevTools page did not appear", timeout=40)


class Page:
    def __init__(self, url):
        import websocket

        self.socket = websocket.create_connection(
            url, timeout=15, suppress_origin=True, http_no_proxy=["127.0.0.1"],
        )
        self.sequence = 0
        self.pointer_scale = None

    def close(self):
        self.socket.close(timeout=1)

    def call(self, method, **params):
        self.sequence += 1
        self.socket.send(json.dumps({"id": self.sequence, "method": method, "params": params}))
        while True:
            reply = json.loads(self.socket.recv())
            if reply.get("id") == self.sequence:
                if "error" in reply:
                    raise RuntimeError(f"{method}: {reply['error']}")
                return reply.get("result", {})

    def eval(self, expression):
        reply = self.call("Runtime.evaluate", expression=expression, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in reply:
            result = reply.get("result", {})
            raise RuntimeError(result.get("description") or reply["exceptionDetails"].get("text"))
        return reply.get("result", {}).get("value")

    def invoke(self, command, **arguments):
        return self.eval(
            f"window.__TAURI_INTERNALS__.invoke({json.dumps(command)}, {json.dumps(arguments)})"
            ".catch(error => { throw new Error(String(error)); })"
        )

    def reload(self):
        self.eval("window.acceptanceBeforeReload = true")
        self.call("Page.reload")

        def loaded():
            try:
                return self.eval("!window.acceptanceBeforeReload && document.readyState === 'complete'")
            except RuntimeError as exc:
                if "context" in str(exc).lower():
                    return False
                raise

        wait_for(loaded, "WebView document did not reload")
        self.pointer_scale = None

    def click(self, selector, count=1, modifiers=0):
        box = self.eval(f"""(() => {{
            const el = document.querySelector({json.dumps(selector)});
            if (!el) return null;
            el.scrollIntoView({{block: 'nearest', inline: 'nearest'}});
            const r = el.getBoundingClientRect();
            const x = r.left + Math.min(r.width / 2, 100), y = r.top + r.height / 2;
            return el.contains(document.elementFromPoint(x, y)) ? [x, y] : null;
        }})()""")
        if box is None:
            raise RuntimeError(f"Cannot hit {selector}")
        if self.pointer_scale is None:
            self.eval("window.acceptancePointerX = null; "
                      "window.addEventListener('mousemove', e => window.acceptancePointerX = e.clientX, {once: true}); true")
            self.call("Input.dispatchMouseEvent", type="mouseMoved", x=400, y=250)
            client_x = wait_for(lambda: self.eval("window.acceptancePointerX"), "Pointer calibration", timeout=3)
            self.pointer_scale = 400 / client_x
        x, y = (value * self.pointer_scale for value in box)
        self.call("Input.dispatchMouseEvent", type="mouseMoved", x=x, y=y)
        for clicks in range(1, count + 1):
            for kind in ("mousePressed", "mouseReleased"):
                self.call("Input.dispatchMouseEvent", type=kind, x=x, y=y, button="left",
                          clickCount=clicks, modifiers=modifiers)

    def key(self, key, code, virtual_key, modifiers=0):
        for kind in ("rawKeyDown", "keyUp"):
            self.call("Input.dispatchKeyEvent", type=kind, key=key, code=code,
                      windowsVirtualKeyCode=virtual_key, modifiers=modifiers)

    def screenshot(self, path):
        data = self.call("Page.captureScreenshot", format="png", fromSurface=True)["data"]
        path.write_bytes(base64.b64decode(data))
