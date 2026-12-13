"""Pure HTTP ComfyUI client with content-addressed `/upload/image` support for images AND audio.

Zero local drive-letter or shared-filesystem assumptions: works identically against
remote Linux cloud GPUs, SSH/RunPod tunnels, LAN workstations, or localhost Windows ComfyUI.
"""

from __future__ import annotations

import mimetypes
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import httpx

from ..config import ComfyConfig
from ..schema.manifest import sha256_file


class ComfyExecutionError(RuntimeError):
    """Raised when ComfyUI fails to validate or execute a workflow graph."""


@dataclass(frozen=True)
class RemoteOutputFile:
    node_id: str
    filename: str
    subfolder: str
    folder_type: str


class ComfyHttpClient:
    def __init__(self, cfg: ComfyConfig, *, transport: httpx.BaseTransport | None = None) -> None:
        self.cfg = cfg
        self.base_url = cfg.url.rstrip("/")
        self.client_id = f"hydra-{uuid.uuid4().hex[:12]}"
        self._uploaded_cache: dict[tuple[str, str], str] = {}
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(cfg.timeout_sec, connect=cfg.connect_timeout_sec),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _request_with_retry(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        last_exc: Exception | None = None
        for attempt in range(self.cfg.max_retries + 2):
            try:
                resp = self._http.request(method, url, **kwargs)
                if resp.status_code in (502, 503, 504, 530) and attempt < self.cfg.max_retries + 1:
                    time.sleep(min(8.0, 1.5 * (attempt + 1)))
                    continue
                return resp
            except httpx.TransportError as exc:
                last_exc = exc
                if attempt >= self.cfg.max_retries + 1:
                    raise
                time.sleep(min(8.0, 1.5 * (attempt + 1)))
        if last_exc:
            raise last_exc
        raise ComfyExecutionError(f"HTTP request failed after retries: {method} {url}")

    def get_system_stats(self) -> dict[str, Any]:
        resp = self._request_with_retry("GET", "/system_stats")
        resp.raise_for_status()
        return resp.json()

    def get_object_info(self, node_class: str | None = None) -> dict[str, Any]:
        endpoint = f"/object_info/{node_class}" if node_class else "/object_info"
        resp = self._request_with_retry("GET", endpoint)
        resp.raise_for_status()
        return resp.json()

    def upload_input_asset(
        self,
        local_path: str | Path,
        *,
        category: str = "assets",
        overwrite: bool = True,
    ) -> str:
        """Upload PNG/JPG/WEBP or WAV/FLAC to ComfyUI `input/` via `/upload/image`.

        Uses SHA256-addressed remote filenames (`<prefix>_<category>/<sha256[:16]><ext>`)
        so repeated references across an episode upload over the network only once.
        Returns the exact string expected by `LoadImage` or `LoadAudio` nodes.
        """
        src = Path(local_path)
        if not src.exists():
            raise FileNotFoundError(f"Input asset does not exist: {src}")

        digest = sha256_file(src)[:16]
        subfolder = f"{self.cfg.upload_prefix}_{category}".strip("/")
        cache_key = (subfolder, digest)
        if cache_key in self._uploaded_cache:
            return self._uploaded_cache[cache_key]

        ext = src.suffix.lower() or ".bin"
        remote_filename = f"{digest}{ext}"
        mime = mimetypes.guess_type(src.name)[0] or "application/octet-stream"

        raw_bytes = src.read_bytes()
        resp: httpx.Response | None = None
        for attempt in range(self.cfg.max_retries + 2):
            try:
                resp = self._http.post(
                    "/upload/image",
                    files={"image": (remote_filename, raw_bytes, mime)},
                    data={
                        "type": "input",
                        "subfolder": subfolder,
                        "overwrite": "true" if overwrite else "false",
                    },
                )
                if resp.status_code in (502, 503, 504, 530) and attempt < self.cfg.max_retries + 1:
                    time.sleep(min(8.0, 1.5 * (attempt + 1)))
                    continue
                break
            except httpx.TransportError:
                if attempt >= self.cfg.max_retries + 1:
                    raise
                time.sleep(min(8.0, 1.5 * (attempt + 1)))
        assert resp is not None
        resp.raise_for_status()
        payload = resp.json()
        returned_sub = str(payload.get("subfolder") or "").strip("/\\")
        returned_name = str(payload.get("name") or remote_filename)
        ref = f"{returned_sub}/{returned_name}" if returned_sub else returned_name
        self._uploaded_cache[cache_key] = ref
        return ref

    def queue_prompt(self, workflow: dict[str, Any]) -> str:
        resp = self._http.post(
            "/prompt",
            json={"prompt": workflow, "client_id": self.client_id},
        )
        if resp.status_code >= 400:
            raise ComfyExecutionError(
                f"ComfyUI rejected workflow ({resp.status_code}): {resp.text[:1000]}"
            )
        data = resp.json()
        if data.get("node_errors"):
            raise ComfyExecutionError(f"ComfyUI node validation errors: {data['node_errors']}")
        prompt_id = data.get("prompt_id")
        if not prompt_id:
            raise ComfyExecutionError(f"Missing prompt_id in /prompt response: {data}")
        return str(prompt_id)

    def wait_for_history(self, prompt_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.cfg.timeout_sec
        transient_failures = 0
        while time.monotonic() < deadline:
            try:
                resp = self._http.get(f"/history/{prompt_id}")
                resp.raise_for_status()
                transient_failures = 0
            except (httpx.TransportError, httpx.HTTPStatusError):
                transient_failures += 1
                # Tolerate ~3 minutes of tunnel hiccups (Cloudflare 530/502) while the GPU keeps rendering
                if transient_failures > max(self.cfg.max_retries + 2, 36):
                    raise
                time.sleep(self.cfg.poll_interval_sec * 2)
                continue
            hist = resp.json()
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    errors = [m for m in (status.get("messages") or []) if m and m[0] == "execution_error"]
                    raise ComfyExecutionError(
                        f"ComfyUI execution failed for {prompt_id}: {errors or status}"
                    )
                if status.get("completed", True):
                    return entry
            time.sleep(self.cfg.poll_interval_sec)
        raise TimeoutError(f"Timed out waiting {self.cfg.timeout_sec}s for ComfyUI prompt {prompt_id}")

    @staticmethod
    def extract_output_files(history_entry: dict[str, Any]) -> list[RemoteOutputFile]:
        results: list[RemoteOutputFile] = []
        outputs = history_entry.get("outputs") or {}
        for node_id, node_out in outputs.items():
            if not isinstance(node_out, dict):
                continue
            for bucket in ("images", "gifs", "videos", "audio"):
                for item in node_out.get(bucket) or []:
                    if isinstance(item, dict) and item.get("filename"):
                        results.append(
                            RemoteOutputFile(
                                node_id=str(node_id),
                                filename=str(item["filename"]),
                                subfolder=str(item.get("subfolder") or ""),
                                folder_type=str(item.get("type") or "output"),
                            )
                        )
        return results

    def download_output(self, remote_file: RemoteOutputFile, dest: str | Path) -> Path:
        out_path = Path(dest)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with self._http.stream(
            "GET",
            "/view",
            params={
                "filename": remote_file.filename,
                "subfolder": remote_file.subfolder,
                "type": remote_file.folder_type,
            },
        ) as resp:
            resp.raise_for_status()
            with out_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=65536):
                    fh.write(chunk)
        return out_path

    def free_vram(self, *, unload_models: bool = True) -> None:
        resp = self._http.post(
            "/free",
            json={"unload_models": unload_models, "free_memory": True},
        )
        resp.raise_for_status()
