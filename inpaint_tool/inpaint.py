"""모자이크 영역 인페인팅 파이프라인: 크롭 -> ComfyUI -> 스티치 (크롭/스티치는 Python 에서 수행).

- 마스크 주변만 잘라 작업 해상도(약 1024²)로 키워서 생성하므로 작은 영역도 디테일이 살아난다.
- 마스크 밖 픽셀은 원본 그대로 유지되고, 알파 채널과 해상도는 원본과 동일하게 보존된다.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from . import mask as mk
from .comfy import ComfyClient, build_inpaint_workflow

DEFAULT_NEGATIVE = "lowres, bad anatomy, bad hands, text, error, blurry, mosaic, censored, pixelated, jpeg artifacts"
GRAY = (128, 128, 128)


@dataclass
class InpaintSettings:
    ckpt: str
    lora: str = ""
    lora_strength: float = 0.8
    positive: str = ""
    negative: str = DEFAULT_NEGATIVE
    denoise: float = 0.85
    steps: int = 28
    cfg: float = 6.0
    sampler: str = "euler_ancestral"
    scheduler: str = "normal"
    grow_px: int = 8          # 마스크 확장 (블록 크기에 비례해 호출 측에서 정함)
    feather_px: int = 6       # 합성 경계 부드럽게
    context: float = 0.6      # 마스크 bbox 주변 맥락 비율
    min_context_px: int = 64
    target_area: int = 1024 * 1024
    seeds: list[int] = field(default_factory=lambda: [1, 2, 3, 4])


def _flatten(rgb: np.ndarray, alpha: np.ndarray | None) -> np.ndarray:
    if alpha is None:
        return rgb
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    return (rgb * a + np.array(GRAY, np.float32) * (1 - a)).astype(np.uint8)


def split_rgba(im: Image.Image) -> tuple[np.ndarray, np.ndarray | None]:
    im.load()
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        rgba = np.array(im.convert("RGBA"))
        return rgba[..., :3].copy(), rgba[..., 3].copy()
    return np.array(im.convert("RGB")), None


def crop_rect(mask_bool: np.ndarray, grow_px: int, s: InpaintSettings) -> tuple[int, int, int, int]:
    h, w = mask_bool.shape
    ys, xs = np.where(mask_bool)
    if ys.size == 0:
        raise ValueError("마스크가 비어 있습니다")
    y0, y1, x0, x1 = ys.min() - grow_px, ys.max() + 1 + grow_px, xs.min() - grow_px, xs.max() + 1 + grow_px
    m = max(s.min_context_px, int(s.context * max(y1 - y0, x1 - x0)))
    return max(0, y0 - m), max(0, x0 - m), min(h, y1 + m), min(w, x1 + m)


def _png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def inpaint_candidates(client: ComfyClient, im: Image.Image, mask_bool: np.ndarray,
                       s: InpaintSettings) -> list[Image.Image]:
    """seeds 마다 한 장씩 후보를 만든다. 반환 이미지는 원본과 같은 해상도/모드(알파 보존)."""
    rgb, alpha = split_rgba(im)
    if mask_bool.shape != rgb.shape[:2]:
        raise ValueError("마스크와 이미지 크기가 다릅니다")
    grown = mk.expand_mask(mask_bool, s.grow_px) > 0.5
    y0, x0, y1, x1 = crop_rect(mask_bool, s.grow_px, s)
    crop = _flatten(rgb, alpha)[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    scale = float(np.clip(np.sqrt(s.target_area / (cw * ch)), 0.5, 3.0))
    ww, wh = max(64, round(cw * scale / 8) * 8), max(64, round(ch * scale / 8) * 8)
    work_img = np.array(Image.fromarray(crop).resize((ww, wh), Image.LANCZOS))
    work_mask = np.array(Image.fromarray((grown[y0:y1, x0:x1] * 255).astype(np.uint8)).resize((ww, wh), Image.NEAREST))
    mask_rgb = np.stack([work_mask] * 3, axis=-1)

    img_name = client.upload_png("mi_image.png", _png(work_img))
    mask_name = client.upload_png("mi_mask.png", _png(mask_rgb))

    feather = mk.expand_mask(mask_bool, s.grow_px, s.feather_px)[y0:y1, x0:x1][..., None]
    out: list[Image.Image] = []
    for seed in s.seeds:
        wf = build_inpaint_workflow(ckpt=s.ckpt, image_name=img_name, mask_name=mask_name,
                                    positive=s.positive, negative=s.negative, seed=seed, steps=s.steps,
                                    cfg=s.cfg, sampler=s.sampler, scheduler=s.scheduler, denoise=s.denoise,
                                    lora=s.lora, lora_strength=s.lora_strength)
        png = client.run(wf)[0]
        gen = Image.open(io.BytesIO(png)).convert("RGB").resize((cw, ch), Image.LANCZOS)
        blended = rgb.copy().astype(np.float32)
        blended[y0:y1, x0:x1] = rgb[y0:y1, x0:x1] * (1 - feather) + np.asarray(gen, np.float32) * feather
        res = np.clip(blended + 0.5, 0, 255).astype(np.uint8)
        if alpha is not None:
            res = np.dstack([res, alpha])
        out.append(Image.fromarray(res))
    return out
