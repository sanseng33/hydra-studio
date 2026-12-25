"""Single-Cell Browser Colab Bootstrap (L4 / A100): MiniMax-H3 ComfyUI + IndexTTS-2 behind ONE Cloudflare URL.

Paste into a Colab cell (or run `!python3 colab_browser_boot.py`) and send the printed `HYDRA_READY_URL` back.
"""
from __future__ import annotations

import concurrent.futures
import http.client
import http.server
import os
import re
import shutil
import socketserver
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

COMFY = Path("/content/ComfyUI")
MODELS = COMFY / "models"
HF_H3 = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main"
INDEXTTS_DIR = Path("/content/index-tts")
INDEXTTS_VENV = Path("/content/indextts_venv")
HYDRA_REPO = Path("/content/hydra-studio")


def run(cmd, **kw):
    print(f"[RUN] {cmd}", flush=True)
    subprocess.run(cmd, shell=isinstance(cmd, str), check=True, **kw)


t0 = time.time()
if shutil.which("aria2c") is None:
    run("apt-get update -qq && apt-get install -y -qq aria2 ffmpeg")
if shutil.which("uv") is None:
    run("pip install -q uv")
cf_bin = Path("/content/cloudflared")
if not cf_bin.exists():
    run(
        "curl -fsSL -o /content/cloudflared "
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 "
        "&& chmod +x /content/cloudflared"
    )

if not COMFY.exists():
    run("git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /content/ComfyUI")
if not HYDRA_REPO.exists():
    run("git clone --depth 1 https://github.com/sanseng33/hydra-studio.git /content/hydra-studio")
else:
    run("git -C /content/hydra-studio pull --ff-only || true")
if not INDEXTTS_DIR.exists():
    run("git clone --depth 1 https://github.com/index-tts/index-tts.git /content/index-tts")

run([sys.executable, "-m", "pip", "install", "-q", "-r", "/content/ComfyUI/requirements.txt"])

import torch

vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3) if torch.cuda.is_available() else 0.0
is_a100 = vram_gb >= 32.0
print(f"[GPU] VRAM={vram_gb:.1f}GB (mode={'A100_HD' if is_a100 else 'L4_480P'})", flush=True)


def setup_indextts2():
    if not (INDEXTTS_VENV / "bin" / "python").exists():
        run(f"uv venv {INDEXTTS_VENV} --python 3.11")
    vpy = str(INDEXTTS_VENV / "bin" / "python")
    if subprocess.run([vpy, "-c", "import torch, indextts.infer_v2, fastapi"], capture_output=True, check=False).returncode != 0:
        run(f"uv pip install --python {vpy} -q torch torchaudio --index-url https://download.pytorch.org/whl/cu124")
        run(f"uv pip install --python {vpy} -q -e {INDEXTTS_DIR} fastapi uvicorn soundfile huggingface_hub pydantic")
    ckpt_dir = INDEXTTS_DIR / "checkpoints"
    if not (ckpt_dir / "config.yaml").exists():
        run(f'{vpy} -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id=\'IndexTeam/IndexTTS-2\', local_dir=\'{ckpt_dir}\')"')
    print("[INDEXTTS2] Ready!", flush=True)


TARGETS = [
    ("vae", "minimax_h3_audio_vae_fp32.safetensors", f"{HF_H3}/vae/minimax_h3_audio_vae_fp32.safetensors"),
    ("vae", "minimax_h3_video_vae_int8_convrot.safetensors", f"{HF_H3}/vae/minimax_h3_video_vae_int8_convrot.safetensors"),
    ("vae", "minimax_h3_image_vae_fp16.safetensors", "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/vae/minimax_h3_image_vae_fp16.safetensors"),
    ("loras", "h3-realism-people-t2v-i2v-r2v.safetensors", "https://huggingface.co/fal/MiniMax-H3-Realism-People-LoRA/resolve/main/h3-realism-people-t2v-i2v-r2v.safetensors"),
    ("diffusion_models", "minimax_h3_image_pruned_int8_convrot.safetensors", "https://huggingface.co/Comfy-Org/MiniMax-H3-Image/resolve/main/diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors"),
    ("text_encoders", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", f"{HF_H3}/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
]
if is_a100:
    TARGETS.extend(
        [
            ("latent_upscale_models", "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors", "https://huggingface.co/LBH-123-AI/Minimax_h3_latent_Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"),
            ("diffusion_models", "minimax_h3_ref2va_int8_convrot.safetensors", f"{HF_H3}/diffusion_models/minimax_h3_ref2va_int8_convrot.safetensors"),
        ]
    )
else:
    TARGETS.append(
        ("diffusion_models", "minimax_h3_ref2va_pruned_int8_convrot.safetensors", f"{HF_H3}/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    )


def dl_one(item):
    subdir, fn, url = item
    d = MODELS / subdir
    d.mkdir(parents=True, exist_ok=True)
    dst = d / fn
    if dst.exists() and dst.stat().st_size > 20 * 1024 * 1024:
        print(f"[SKIP] {subdir}/{fn}", flush=True)
        return
    subprocess.run(["aria2c", "-c", "-x", "16", "-s", "16", "-k", "4M", "--console-log-level=warn", "--summary-interval=30", "-d", str(d), "-o", fn, url], check=True)
    print(f"[DONE] {subdir}/{fn} ({dst.stat().st_size / 1e9:.2f} GB)", flush=True)


def dl_all():
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(dl_one, TARGETS))


with concurrent.futures.ThreadPoolExecutor(max_workers=2) as top_ex:
    f1 = top_ex.submit(setup_indextts2)
    f2 = top_ex.submit(dl_all)
    f1.result()
    f2.result()

for pat in ("ComfyUI/main.py", "dramatic_tts_server.py", "hydra_proxy.py", "cloudflared tunnel"):
    subprocess.run(["pkill", "-f", pat], check=False)
time.sleep(1)

# 1. Start IndexTTS-2 (will be shut down via POST /tts/shutdown right after 8 lines finish!)
tts_env = dict(os.environ)
tts_env["PYTHONPATH"] = f"{INDEXTTS_DIR}:{tts_env.get('PYTHONPATH', '')}"
tts_env["HYDRA_INDEXTTS2_DIR"] = str(INDEXTTS_DIR / "checkpoints")
tts_env["HYDRA_SKIP_QWEN_VD"] = "1"
subprocess.Popen(
    [str(INDEXTTS_VENV / "bin" / "python"), str(HYDRA_REPO / "scripts" / "dramatic_tts_server.py"), "--engine", "cuda", "--host", "127.0.0.1", "--port", "18890", "--cache-dir", "/content/hydra_tts_cache"],
    env=tts_env,
    stdin=subprocess.DEVNULL,
    stdout=open("/content/indextts2.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)

# 2. Start ComfyUI (idle 0GB VRAM until Stage 3)
cache_flags = ["--cache-lru", "4"] if is_a100 else ["--cache-none"]
subprocess.Popen(
    [sys.executable, "/content/ComfyUI/main.py", "--listen", "127.0.0.1", "--port", "8188", *cache_flags, "--disable-mmap"],
    stdin=subprocess.DEVNULL,
    stdout=open("/content/comfyui.log", "w"),
    stderr=subprocess.STDOUT,
    start_new_session=True,
)

# 3. Single-port reverse proxy (8199): /tts/* -> 18890, /tts/shutdown kills TTS to free 100% VRAM, /* -> ComfyUI 8188
proxy_code = r'''
import http.client, http.server, socketserver, subprocess

HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade", "host"}

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *args):
        pass
    def _proxy(self):
        if self.path == "/tts/shutdown":
            subprocess.run(["pkill", "-f", "dramatic_tts_server.py"], check=False)
            body = b'{"status":"tts_stopped"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path.startswith("/tts/"):
            port = 18890
            target_path = self.path[4:]
        else:
            port = 8188
            target_path = self.path
        length = int(self.headers.get("Content-Length", "0") or "0")
        req_body = self.rfile.read(length) if length > 0 else None
        fwd_headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
        try:
            conn.request(self.command, target_path, body=req_body, headers=fwd_headers)
            resp = conn.getresponse()
            data = resp.read()
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP and k.lower() != "content-length":
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as exc:
            err = str(exc).encode()
            self.send_response(502)
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
        finally:
            conn.close()
    do_GET = do_POST = do_PUT = do_DELETE = do_HEAD = _proxy

class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True

ThreadedServer(("127.0.0.1", 8199), Handler).serve_forever()
'''
Path("/content/hydra_proxy.py").write_text(proxy_code, encoding="utf-8")
subprocess.Popen([sys.executable, "/content/hydra_proxy.py"], stdin=subprocess.DEVNULL, stdout=open("/content/proxy.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)


def wait_http(url: str, label: str, timeout_s: int = 180):
    for _ in range(timeout_s):
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    print(f"[{label}] UP!", flush=True)
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"[{label}] timeout")


wait_http("http://127.0.0.1:8188/system_stats", "COMFYUI", 120)
wait_http("http://127.0.0.1:18890/health", "INDEXTTS2", 180)
wait_http("http://127.0.0.1:8199/system_stats", "PROXY", 30)

lp = Path("/content/cloudflared.log")
subprocess.Popen([str(cf_bin), "tunnel", "--no-autoupdate", "--protocol", "http2", "--url", "http://127.0.0.1:8199"], stdin=subprocess.DEVNULL, stdout=open(lp, "w"), stderr=subprocess.STDOUT, start_new_session=True)
cf_url = ""
for _ in range(40):
    m = re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com", lp.read_text(errors="ignore"))
    if m:
        cf_url = m[-1]
        break
    time.sleep(1)
print("=" * 64, flush=True)
print(f"HYDRA_READY_URL={cf_url}", flush=True)
print(f"Boot finished in {time.time() - t0:.1f}s! Send HYDRA_READY_URL back.", flush=True)
print("=" * 64, flush=True)
