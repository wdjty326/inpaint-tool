"""UI 가 호출하는 작업 로직 (Gradio 와 분리해 테스트 가능하게 둔다)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import dataset as ds
from . import comfy_proc, deps
from . import inpaint as ip
from . import mask as mk
from .comfy import ComfyClient
from .project import Project
from .settings import load_tools


def load_rgb_white(path: Path) -> np.ndarray:
    """모자이크 탐지/표시용: 알파는 흰 배경에 합성한 RGB."""
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    return np.array(Image.alpha_composite(bg, im).convert("RGB"))


def patterns(text: str) -> list[str]:
    return [ln.strip() for ln in text.replace(",", "\n").splitlines() if ln.strip()]


class Session:
    def __init__(self):
        self.project: Project | None = None
        self.prev: tuple[np.ndarray, np.ndarray] | None = None  # (이전 이미지, 이전 확정 마스크)
        self.cands: list[Image.Image] = []

    # ---- 프로젝트 ----
    def open_project(self, root: str, game_dir: str = "", token: str = "") -> str:
        r = Path(root)
        if (r / "project.json").exists():
            self.project = Project.load(r)
            if game_dir:
                self.project.config["game_dir"] = str(Path(game_dir).resolve())
            if token:
                self.project.config["trigger_token"] = token
            self.project.save()
            return f"프로젝트를 불러왔습니다: {r}"
        if not game_dir:
            raise ValueError("새 프로젝트에는 게임 폴더가 필요합니다")
        self.project = Project.create(r, Path(game_dir), **({"trigger_token": token} if token else {}))
        return f"프로젝트를 만들었습니다: {r}"

    def need(self) -> Project:
        if self.project is None:
            raise ValueError("먼저 프로젝트를 열거나 만드세요")
        return self.project

    def import_game(self, subdir: str, progress=None) -> str:
        p = self.need()
        r = p.import_game(subdir or None, progress)
        msg = f"복호화 {r['imported']}개 완료 (파일 총 {len(p.manifest.get('files', {}))}개 등록)."
        if r["skipped"]:
            msg += f"\n건너뜀 {len(r['skipped'])}개: " + "; ".join(f"{a} ({b})" for a, b in r["skipped"][:5])
        return msg

    # ---- 선택 ----
    def set_selection(self, train_text: str, target_text: str) -> tuple[str, list[str], list[str]]:
        p = self.need()
        p.config["train_include"] = patterns(train_text)
        p.config["target_include"] = patterns(target_text)
        p.save()
        tr, tg = p.train_files(), p.target_files()
        return f"학습용 {len(tr)}장, 복원 대상 {len(tg)}장", tr, tg

    def thumbs(self, rels: list[str], limit: int = 24) -> list[tuple[Image.Image, str]]:
        p = self.need()
        out = []
        for rel in rels[:limit]:
            im = Image.fromarray(load_rgb_white(p.source_path(rel)))
            im.thumbnail((256, 256))
            out.append((im, rel))
        return out

    # ---- 학습 준비 ----
    def build_dataset(self, repeats_base: int, group_diffs: bool, extra_tags: str) -> str:
        rep = ds.build_dataset(self.need(), repeats_base=int(repeats_base), group_diffs=group_diffs,
                               extra_tags=extra_tags)
        msg = (f"데이터셋 생성: 이미지 {rep['images']}장, 차분 그룹 {rep['groups']}개, "
               f"반복 포함 총 {rep['total_repeated']}회/에폭")
        if rep["skipped"]:
            msg += f"\n제외 {len(rep['skipped'])}장(부품 레이어): " + ", ".join(
                f"{Path(x['rel']).name} {x['size']}" for x in rep["skipped"][:5])
        return msg

    # ---- 마스크 ----
    def mask_path(self, rel: str) -> Path:
        return self.need().masks_dir / Path(rel).with_suffix(".png")

    def load_target(self, rel: str) -> tuple[np.ndarray, np.ndarray | None]:
        p = self.need()
        img = load_rgb_white(p.source_path(rel))
        mp = self.mask_path(rel)
        mask = np.array(Image.open(mp).convert("L")) > 127 if mp.exists() else None
        return img, mask

    def save_mask(self, rel: str, mask: np.ndarray) -> None:
        mp = self.mask_path(rel)
        mp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray((mask.astype(np.uint8) * 255)).save(mp)

    @staticmethod
    def editor_value(img: np.ndarray, mask: np.ndarray | None) -> dict:
        layers = []
        if mask is not None and mask.any():
            layer = np.zeros(img.shape[:2] + (4,), np.uint8)
            layer[mask] = (255, 0, 0, 200)
            layers.append(layer)
        return {"background": img, "layers": layers, "composite": None}

    @staticmethod
    def editor_to_mask(value: dict | None, shape: tuple[int, int]) -> np.ndarray:
        m = np.zeros(shape, bool)
        if not value:
            return m
        for layer in value.get("layers") or []:
            if layer is None:
                continue
            a = np.asarray(layer)
            if a.ndim != 3 or a.shape[2] != 4:
                continue
            alpha = a[..., 3]
            if alpha.shape != shape:  # 편집기가 캔버스 크기로 돌려주는 경우 원본 크기로 맞춘다
                alpha = np.array(Image.fromarray(alpha).resize((shape[1], shape[0]), Image.NEAREST))
            m |= alpha > 10
        return m

    def learn_signature(self, rel: str, mask: np.ndarray) -> dict:
        p = self.need()
        img, _ = self.load_target(rel)
        sig = mk.estimate_signature(img, mask)
        p.config["mosaic_signature"] = sig
        p.save()
        self.save_mask(rel, mask)
        self.prev = (img, mask)
        return sig

    def propose(self, rel: str) -> dict:
        p = self.need()
        sig = p.config.get("mosaic_signature")
        if not sig:
            raise ValueError("먼저 수동 마스크로 시그니처를 학습하세요")
        img, _ = self.load_target(rel)
        prior_img, prior_mask = self.prev if self.prev else (None, None)
        return mk.propose_mask(img, sig, prior_img, prior_mask)

    def accept_mask(self, rel: str, mask: np.ndarray, refine: bool = True) -> str:
        """사용자가 확인/수정한 마스크를 저장하고, 시그니처를 보정하며, 다음 전파의 기준으로 삼는다."""
        img, _ = self.load_target(rel)
        self.save_mask(rel, mask)
        self.prev = (img, mask)
        note = ""
        if refine and mask.any():
            try:
                sig = mk.estimate_signature(img, mask)
                self.need().config["mosaic_signature"] = sig
                self.need().save()
                note = f" (시그니처 갱신 p={sig['p']})"
            except mk.MosaicNotFound:
                note = " (시그니처 유지)"
        return f"마스크 저장: {rel}{note}"

    # ---- 인페인팅 ----
    def settings_from_ui(self, positive_extra: str, denoise: float, lora_strength: float, steps: int, cfg: float,
                         n_candidates: int, seed: int) -> ip.InpaintSettings:
        p = self.need()
        tools = load_tools()
        sig = p.config.get("mosaic_signature") or {"p": 8}
        pos = ", ".join(x for x in (p.config["trigger_token"], positive_extra.strip()) if x)
        return ip.InpaintSettings(
            ckpt=tools["base_checkpoint"], lora=p.config.get("lora", ""), lora_strength=float(lora_strength),
            positive=pos, denoise=float(denoise), steps=int(steps), cfg=float(cfg),
            grow_px=max(4, sig["p"] // 2 + 2), feather_px=max(4, sig["p"] // 2),
            seeds=[int(seed) + i for i in range(int(n_candidates))])

    def generate(self, rel: str, mask: np.ndarray, settings: ip.InpaintSettings) -> list[Image.Image]:
        comfy_proc.ensure_running()  # setup 으로 구성한 ComfyUI 면 필요할 때 자동 실행
        checks = deps.check_feature("inpaint")
        if not all(c.ok for c in checks):
            raise RuntimeError(deps.format_failures(checks))
        p = self.need()
        client = ComfyClient(load_tools()["comfyui_url"])
        return ip.inpaint_candidates(client, Image.open(p.source_path(rel)), mask, settings)

    def confirm(self, rel: str, image: Image.Image) -> str:
        p = self.need()
        dst = p.result_path(rel)
        dst.parent.mkdir(parents=True, exist_ok=True)
        image.save(dst)
        return f"결과 확정: {dst}"
