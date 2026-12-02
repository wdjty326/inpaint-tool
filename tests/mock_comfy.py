"""ComfyUI HTTP API 흉내 서버 (테스트용). 실제 생성 대신 마스크 영역을 단색으로 칠한 PNG 를 돌려준다."""
import io
import json
import threading
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

FILL = (200, 40, 40)


class MockComfy:
    def __init__(self):
        self.uploads: dict[str, bytes] = {}
        self.history: dict[str, dict] = {}
        self.views: dict[str, bytes] = {}
        self.workflows: list[dict] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # noqa: D401
                pass

            def _send(self, code, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                u = urlparse(self.path)
                if u.path == "/system_stats":
                    return self._send(200, {"system": {}})
                if u.path == "/object_info/CheckpointLoaderSimple":
                    return self._send(200, {"CheckpointLoaderSimple": {"input": {"required": {"ckpt_name": [["m.safetensors"]]}}}})
                if u.path == "/object_info/LoraLoader":
                    return self._send(200, {"LoraLoader": {"input": {"required": {"lora_name": [["style.safetensors"]]}}}})
                if u.path.startswith("/history/"):
                    pid = u.path.rsplit("/", 1)[1]
                    return self._send(200, {pid: outer.history[pid]} if pid in outer.history else {})
                if u.path == "/view":
                    fn = parse_qs(u.query)["filename"][0]
                    return self._send(200, outer.views[fn], "image/png")
                self._send(404, {})

            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(n)
                if self.path == "/upload/image":
                    msg = BytesParser(policy=default).parsebytes(
                        b"Content-Type: " + self.headers["Content-Type"].encode() + b"\r\n\r\n" + body)
                    for part in msg.iter_parts():
                        if part.get_param("name", header="content-disposition") == "image":
                            name = part.get_filename()
                            outer.uploads[name] = part.get_payload(decode=True)
                            return self._send(200, {"name": name, "subfolder": "", "type": "input"})
                if self.path == "/prompt":
                    wf = json.loads(body)["prompt"]
                    outer.workflows.append(wf)
                    img = Image.open(io.BytesIO(outer.uploads[wf["5"]["inputs"]["image"]])).convert("RGB")
                    msk = np.array(Image.open(io.BytesIO(outer.uploads[wf["6"]["inputs"]["image"]])).convert("L")) > 127
                    arr = np.array(img)
                    arr[msk] = FILL
                    buf = io.BytesIO()
                    Image.fromarray(arr).save(buf, format="PNG")
                    pid = f"p{len(outer.workflows)}"
                    fn = f"out_{pid}.png"
                    outer.views[fn] = buf.getvalue()
                    outer.history[pid] = {"status": {"status_str": "success"},
                                          "outputs": {"10": {"images": [{"filename": fn, "subfolder": "", "type": "output"}]}}}
                    return self._send(200, {"prompt_id": pid})
                self._send(404, {})

        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
