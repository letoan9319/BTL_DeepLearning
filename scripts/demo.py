"""Serve the local English–Vietnamese translation demo."""
import argparse
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import torch

from scripts.corpus import ROOT, normalize
from scripts.decoding import BOS, EOS
from scripts.train_transformer import load_best
from scripts.transformer import translate

DEFAULT_RUN = ROOT / "artifacts/transformer-e30-p5-dedup/transformer/bpe"


class Translator:
    def __init__(self, folder):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.tokenizers, self.config = load_best(folder, self.device)
        self.lock = Lock()

    @torch.inference_mode()
    def run(self, text):
        source, target = self.tokenizers
        encoded = source.encode(text)
        if len(encoded) > self.config.limit - 2:
            raise ValueError(f"Câu vượt quá {self.config.limit - 2} token. Hãy chia thành câu ngắn hơn.")
        with self.lock:
            src = torch.tensor([[BOS, *encoded, EOS]], device=self.device)
            ids = translate(self.model, src, width=4, limit=self.config.limit) or [EOS]
            _, attention = self.model(src, src.new_tensor([[BOS, *ids[:-1]]]))
            return dict(translation=target.decode(ids), source=[source.vocab[i] for i in src[0].tolist()],
                        target=[target.vocab[i] for i in ids], heads=attention[-1][0].tolist(),
                        layer=len(attention))


class Handler(SimpleHTTPRequestHandler):
    def reply(self, code, result):
        body = json.dumps(result, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != "/translate":
            return self.send_error(404)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16384:
                raise ValueError("Kích thước yêu cầu không hợp lệ.")
            payload = json.loads(self.rfile.read(size))
            raw = payload.get("text") if isinstance(payload, dict) else None
            text = normalize(raw) if isinstance(raw, str) else ""
            if not text or len(text) > 1000:
                raise ValueError("Hãy nhập từ 1 đến 1.000 ký tự tiếng Anh.")
            result = self.server.translator.run(text)
        except ValueError as exc:
            return self.reply(400, {"error": str(exc)})
        except Exception:
            self.log_error("Inference failed")
            return self.reply(500, {"error": "Không thể dịch câu này. Vui lòng thử lại."})
        self.reply(200, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()
    if not (args.checkpoint / "best.pt").is_file():
        parser.error(f"Thiếu {args.checkpoint / 'best.pt'}. Chọn thư mục checkpoint bằng --checkpoint.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    translator = Translator(args.checkpoint)
    handler = partial(Handler, directory=str(ROOT / "demo"))
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        server.translator = translator
        print(f"http://127.0.0.1:{args.port}", flush=True)
        server.serve_forever()

