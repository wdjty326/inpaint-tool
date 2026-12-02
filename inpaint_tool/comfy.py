"""ComfyUI HTTP API 클라이언트와 인페인팅 워크플로 생성기 (ComfyUI 기본 노드만 사용)."""
from __future__ import annotations

import io
import json
import time
import urllib.parse
import uuid

import requests


class ComfyError(Exception):
    pass


class ComfyClient:
    def __init__(self, url: str = "http://127.0.0.1:8188", timeout: float = 600.0):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.client_id = str(uuid.uuid4())

    def alive(self) -> bool:
        try:
            return requests.get(self.url + "/system_stats", timeout=3).ok
        except requests.RequestException:
            return False

    def _choices(self, node: str, field: str) -> list[str]:
        r = requests.get(f"{self.url}/object_info/{node}", timeout=10)
        r.raise_for_status()
        spec = r.json()[node]["input"]["required"][field]
        return list(spec[0])

    def list_checkpoints(self) -> list[str]:
        return self._choices("CheckpointLoaderSimple", "ckpt_name")

    def list_loras(self) -> list[str]:
        return self._choices("LoraLoader", "lora_name")

    def upload_png(self, name: str, png: bytes) -> str:
        r = requests.post(self.url + "/upload/image", files={"image": (name, png, "image/png")},
                          data={"overwrite": "true"}, timeout=60)
        r.raise_for_status()
        return r.json()["name"]

    def run(self, workflow: dict, poll: float = 0.5) -> list[bytes]:
        """워크플로를 실행하고 SaveImage 출력 PNG 바이트 목록을 돌려준다."""
        r = requests.post(self.url + "/prompt", json={"prompt": workflow, "client_id": self.client_id}, timeout=30)
        if not r.ok:
            raise ComfyError(f"/prompt 거부됨: {r.text[:500]}")
        pid = r.json()["prompt_id"]
        deadline = time.time() + self.timeout
        while time.time() < deadline:
            h = requests.get(f"{self.url}/history/{pid}", timeout=30).json()
            if pid in h:
                entry = h[pid]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    raise ComfyError(f"ComfyUI 실행 오류: {json.dumps(status.get('messages', ''))[:500]}")
                imgs = []
                for out in entry.get("outputs", {}).values():
                    for im in out.get("images", []):
                        q = urllib.parse.urlencode({k: im[k] for k in ("filename", "subfolder", "type")})
                        v = requests.get(f"{self.url}/view?{q}", timeout=60)
                        v.raise_for_status()
                        imgs.append(v.content)
                if imgs:
                    return imgs
                raise ComfyError("출력 이미지가 없습니다")
            time.sleep(poll)
        raise ComfyError("ComfyUI 실행 시간 초과")


def build_inpaint_workflow(*, ckpt: str, image_name: str, mask_name: str, positive: str, negative: str,
                           seed: int, steps: int = 28, cfg: float = 6.0, sampler: str = "euler_ancestral",
                           scheduler: str = "normal", denoise: float = 0.85, lora: str = "",
                           lora_strength: float = 0.8, prefix: str = "mosaic_inpaint") -> dict:
    """체크포인트(+LoRA) -> InpaintModelConditioning -> KSampler -> VAEDecode -> SaveImage."""
    wf: dict = {"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt},
                      "_meta": {"title": "checkpoint"}}}
    model, clip = ["1", 0], ["1", 1]
    if lora:
        wf["2"] = {"class_type": "LoraLoader",
                   "inputs": {"model": model, "clip": clip, "lora_name": lora,
                              "strength_model": lora_strength, "strength_clip": lora_strength},
                   "_meta": {"title": "lora"}}
        model, clip = ["2", 0], ["2", 1]
    wf["3"] = {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": clip},
               "_meta": {"title": "positive"}}
    wf["4"] = {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": clip},
               "_meta": {"title": "negative"}}
    wf["5"] = {"class_type": "LoadImage", "inputs": {"image": image_name}, "_meta": {"title": "image"}}
    wf["6"] = {"class_type": "LoadImageMask", "inputs": {"image": mask_name, "channel": "red"},
               "_meta": {"title": "mask"}}
    wf["7"] = {"class_type": "InpaintModelConditioning",
               "inputs": {"positive": ["3", 0], "negative": ["4", 0], "vae": ["1", 2],
                          "pixels": ["5", 0], "mask": ["6", 0], "noise_mask": True},
               "_meta": {"title": "inpaint conditioning"}}
    wf["8"] = {"class_type": "KSampler",
               "inputs": {"model": model, "seed": seed, "steps": steps, "cfg": cfg,
                          "sampler_name": sampler, "scheduler": scheduler,
                          "positive": ["7", 0], "negative": ["7", 1], "latent_image": ["7", 2],
                          "denoise": denoise},
               "_meta": {"title": "sampler"}}
    wf["9"] = {"class_type": "VAEDecode", "inputs": {"samples": ["8", 0], "vae": ["1", 2]},
               "_meta": {"title": "decode"}}
    wf["10"] = {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": prefix},
                "_meta": {"title": "save"}}
    return wf
