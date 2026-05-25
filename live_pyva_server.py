#!/usr/bin/env python3
import argparse
import json
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np
import torch

from crossView import CrossViewTransformer, CycledViewProjection, model


torch.backends.cudnn.benchmark = True


PAGE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PYVA Live BEV</title>
  <style>
    :root {
      color-scheme: dark;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #101214;
      color: #f2f5f7;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      display: flex;
      flex-direction: column;
      background: #101214;
    }
    header {
      height: 56px;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 0 18px;
      border-bottom: 1px solid #2a3035;
      background: #161a1e;
    }
    h1 {
      margin: 0;
      font-size: 18px;
      font-weight: 650;
      letter-spacing: 0;
    }
    #status {
      font-size: 13px;
      color: #aeb8c2;
      white-space: nowrap;
    }
    main {
      flex: 1;
      display: grid;
      grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
      gap: 12px;
      padding: 12px;
      min-height: 0;
    }
    section {
      min-width: 0;
      min-height: 0;
      display: flex;
      flex-direction: column;
      border: 1px solid #2a3035;
      background: #0b0d0f;
    }
    .label {
      height: 34px;
      display: flex;
      align-items: center;
      padding: 0 12px;
      border-bottom: 1px solid #2a3035;
      color: #cbd3da;
      font-size: 13px;
      font-weight: 600;
    }
    .frame {
      flex: 1;
      min-height: 0;
      display: grid;
      place-items: center;
      overflow: hidden;
      background: #050607;
    }
    img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: block;
    }
    @media (max-width: 900px) {
      header {
        height: auto;
        min-height: 56px;
        align-items: flex-start;
        flex-direction: column;
        gap: 4px;
        padding: 10px 12px;
      }
      main { grid-template-columns: 1fr; }
      #status { white-space: normal; }
    }
  </style>
</head>
<body>
  <header>
    <h1>PYVA Live BEV</h1>
    <div id="status">Starting</div>
  </header>
  <main>
    <section>
      <div class="label">Front Camera</div>
      <div class="frame"><img src="/camera.mjpg" alt="Front camera stream"></div>
    </section>
    <section>
      <div class="label">BEV Road Layout</div>
      <div class="frame"><img src="/bev.mjpg" alt="BEV road layout stream"></div>
    </section>
  </main>
  <script>
    async function refreshStatus() {
      try {
        const response = await fetch('/api/status', { cache: 'no-store' });
        const data = await response.json();
        const parts = [
          data.camera_ok ? 'camera on' : 'camera waiting',
          data.model_ok ? 'model on' : 'model loading',
          `frames ${data.camera_frames}`,
          `bev ${data.bev_frames}`,
          `infer ${data.inference_fps.toFixed(2)} fps`,
          `cuda ${data.cuda_allocated_mib.toFixed(0)} MiB`
        ];
        document.getElementById('status').textContent = parts.join(' | ');
      } catch (error) {
        document.getElementById('status').textContent = 'status unavailable';
      }
    }
    setInterval(refreshStatus, 1000);
    refreshStatus();
  </script>
</body>
</html>
"""


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.condition = threading.Condition(self.lock)
        self.stop = False
        self.camera_ok = False
        self.model_ok = False
        self.camera_frames = 0
        self.bev_frames = 0
        self.last_error = ""
        self.last_frame = None
        self.camera_jpg = placeholder_jpg("Waiting for camera", (1280, 720))
        self.bev_jpg = placeholder_jpg("Loading PYVA model", (512, 512))
        self.inference_fps = 0.0
        self.cuda_allocated_mib = 0.0
        self.cuda_reserved_mib = 0.0


def placeholder_jpg(text, size):
    width, height = size
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:] = (14, 17, 20)
    cv2.putText(
        image,
        text,
        (32, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (220, 226, 232),
        2,
        cv2.LINE_AA,
    )
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        raise RuntimeError("Could not encode placeholder")
    return encoded.tobytes()


def load_models(model_path, device):
    models = {}
    encoder_path = os.path.join(model_path, "encoder.pth")
    encoder_dict = torch.load(encoder_path, map_location=device)
    feed_height = encoder_dict["height"]
    feed_width = encoder_dict["width"]

    models["encoder"] = model.Encoder(18, feed_width, feed_height, False)
    filtered_dict_enc = {
        k: v for k, v in encoder_dict.items() if k in models["encoder"].state_dict()
    }
    models["encoder"].load_state_dict(filtered_dict_enc)

    cvp_path = os.path.join(model_path, "CycledViewProjection.pth")
    cvp_dict = torch.load(cvp_path, map_location=device)
    models["CycledViewProjection"] = CycledViewProjection(in_dim=8)
    filtered_dict_cvp = {
        k: v
        for k, v in cvp_dict.items()
        if k in models["CycledViewProjection"].state_dict()
    }
    models["CycledViewProjection"].load_state_dict(filtered_dict_cvp)

    cvt_path = os.path.join(model_path, "CrossViewTransformer.pth")
    cvt_dict = torch.load(cvt_path, map_location=device)
    models["CrossViewTransformer"] = CrossViewTransformer(128)
    filtered_dict_cvt = {
        k: v
        for k, v in cvt_dict.items()
        if k in models["CrossViewTransformer"].state_dict()
    }
    models["CrossViewTransformer"].load_state_dict(filtered_dict_cvt)

    decoder_path = os.path.join(model_path, "decoder.pth")
    decoder_dict = torch.load(decoder_path, map_location=device)
    models["decoder"] = model.Decoder(models["encoder"].resnet_encoder.num_ch_enc)
    filtered_dict_dec = {
        k: v for k, v in decoder_dict.items() if k in models["decoder"].state_dict()
    }
    models["decoder"].load_state_dict(filtered_dict_dec)

    for module in models.values():
        module.to(device)
        module.eval()

    return models, feed_width, feed_height


def open_camera(device, width, height, fps):
    capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open camera {device}")
    return capture


def camera_loop(state, device, width, height, fps):
    capture = None
    while True:
        with state.lock:
            if state.stop:
                break

        if capture is None:
            try:
                capture = open_camera(device, width, height, fps)
                with state.lock:
                    state.camera_ok = True
                    state.last_error = ""
            except Exception as error:
                with state.lock:
                    state.camera_ok = False
                    state.last_error = str(error)
                time.sleep(1.0)
                continue

        ok, frame = capture.read()
        if not ok or frame is None:
            capture.release()
            capture = None
            with state.lock:
                state.camera_ok = False
                state.last_error = "Camera read failed"
            time.sleep(0.2)
            continue

        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            continue

        with state.condition:
            state.last_frame = frame
            state.camera_jpg = encoded.tobytes()
            state.camera_frames += 1
            state.condition.notify_all()

    if capture is not None:
        capture.release()


def preprocess_frame(frame, feed_width, feed_height, device):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (feed_width, feed_height), interpolation=cv2.INTER_LANCZOS4)
    tensor = torch.from_numpy(resized).to(device=device, dtype=torch.float32)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).div_(255.0)
    return tensor


def run_pyva(models, input_tensor):
    features = models["encoder"](input_tensor)
    transform_feature, retransform_features = models["CycledViewProjection"](features)
    features = models["CrossViewTransformer"](
        features, transform_feature, retransform_features
    )
    return models["decoder"](features, is_training=False)


def bev_to_jpg(tv):
    tv_np = tv.squeeze().detach().cpu().numpy()
    bev = np.zeros((tv_np.shape[1], tv_np.shape[2]), dtype=np.uint8)
    bev[tv_np[1] > tv_np[0]] = 255
    bev = cv2.resize(bev, (512, 512), interpolation=cv2.INTER_NEAREST)
    bev = cv2.cvtColor(bev, cv2.COLOR_GRAY2BGR)
    ok, encoded = cv2.imencode(".jpg", bev, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("Could not encode BEV frame")
    return encoded.tobytes()


def inference_loop(state, model_path):
    device = torch.device("cuda")
    try:
        models, feed_width, feed_height = load_models(model_path, device)
        with state.lock:
            state.model_ok = True
            state.last_error = ""
    except Exception as error:
        with state.lock:
            state.model_ok = False
            state.last_error = str(error)
            state.bev_jpg = placeholder_jpg("Model load failed", (512, 512))
        return

    latest_seen = 0
    torch.cuda.reset_peak_memory_stats(device)

    while True:
        with state.condition:
            state.condition.wait_for(
                lambda: state.stop or state.camera_frames != latest_seen,
                timeout=1.0,
            )
            if state.stop:
                break
            frame = None if state.last_frame is None else state.last_frame.copy()
            latest_seen = state.camera_frames

        if frame is None:
            continue

        try:
            started = time.perf_counter()
            with torch.inference_mode():
                input_tensor = preprocess_frame(frame, feed_width, feed_height, device)
                tv = run_pyva(models, input_tensor)
                torch.cuda.synchronize()
            elapsed = max(time.perf_counter() - started, 1e-6)
            bev_jpg = bev_to_jpg(tv)
            allocated = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            reserved = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
            with state.lock:
                state.bev_jpg = bev_jpg
                state.bev_frames += 1
                state.inference_fps = 1.0 / elapsed
                state.cuda_allocated_mib = allocated
                state.cuda_reserved_mib = reserved
                state.last_error = ""
        except Exception as error:
            with state.lock:
                state.last_error = str(error)
            time.sleep(0.1)


class LiveHandler(BaseHTTPRequestHandler):
    state = None

    def log_message(self, format, *args):
        return

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self.send_bytes(HTTPStatus.OK, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if parsed.path == "/api/status":
            self.send_status()
            return
        if parsed.path == "/camera.mjpg":
            self.stream_frames("camera_jpg")
            return
        if parsed.path == "/bev.mjpg":
            self.stream_frames("bev_jpg")
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def send_bytes(self, status, body, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_status(self):
        with self.state.lock:
            payload = {
                "camera_ok": self.state.camera_ok,
                "model_ok": self.state.model_ok,
                "camera_frames": self.state.camera_frames,
                "bev_frames": self.state.bev_frames,
                "inference_fps": self.state.inference_fps,
                "cuda_allocated_mib": self.state.cuda_allocated_mib,
                "cuda_reserved_mib": self.state.cuda_reserved_mib,
                "last_error": self.state.last_error,
            }
        body = json.dumps(payload).encode("utf-8")
        self.send_bytes(HTTPStatus.OK, body, "application/json")

    def stream_frames(self, attr):
        boundary = "frame"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        last_frame = None
        try:
            while True:
                with self.state.condition:
                    self.state.condition.wait(timeout=0.05)
                    jpg = getattr(self.state, attr)
                if jpg is last_frame:
                    time.sleep(0.02)
                    continue
                last_frame = jpg
                self.wfile.write(
                    f"--{boundary}\r\n"
                    "Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                )
                self.wfile.write(jpg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError):
            return


def parse_args():
    parser = argparse.ArgumentParser(description="Live PYVA camera viewer")
    parser.add_argument("--model_path", default="models/odometry-road")
    parser.add_argument("--device", default="/dev/video0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    return parser.parse_args()


def main():
    args = parse_args()
    state = SharedState()
    LiveHandler.state = state

    camera_thread = threading.Thread(
        target=camera_loop,
        args=(state, args.device, args.width, args.height, args.fps),
        daemon=True,
    )
    model_thread = threading.Thread(
        target=inference_loop,
        args=(state, args.model_path),
        daemon=True,
    )
    camera_thread.start()
    model_thread.start()

    server = ThreadingHTTPServer((args.host, args.port), LiveHandler)
    print(f"PYVA live viewer: http://{args.host}:{args.port}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with state.condition:
            state.stop = True
            state.condition.notify_all()
        server.server_close()


if __name__ == "__main__":
    main()
