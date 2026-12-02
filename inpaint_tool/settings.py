"""앱 전역 설정 (외부 도구 경로). tools.json 은 앱 폴더에 저장하며 게임/작가 정보는 담지 않는다."""
from __future__ import annotations

import json
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
TOOLS_FILE = APP_ROOT / "tools.json"

DEFAULT_TOOLS = {
    "comfyui_url": "http://127.0.0.1:8188",
    "comfyui_dir": "",        # 예: D:/ComfyUI_windows_portable/ComfyUI  (models/ 가 있는 폴더)
    "comfyui_python": "",     # setup 으로 구성한 ComfyUI 의 python.exe (있으면 필요할 때 자동 실행)
    "kohya_dir": "",          # 예: D:/kohya_ss/sd-scripts
    "kohya_python": "",       # 예: D:/kohya_ss/sd-scripts/venv/Scripts/python.exe
    "base_checkpoint": "",    # ComfyUI models/checkpoints 안의 SDXL 체크포인트 파일명
}


CKPT_EXTS = (".safetensors", ".ckpt", ".pt", ".pth")


def resolve_checkpoint(cfg: dict) -> str:
    """base_checkpoint 가 확장자 없이 적혀 있어도 models/checkpoints 안의 실제 파일명으로 보정한다."""
    name, d = cfg.get("base_checkpoint", ""), cfg.get("comfyui_dir", "")
    if not name or not d:
        return name
    ckdir = Path(d) / "models" / "checkpoints"
    if (ckdir / name).is_file():
        return name
    for ext in CKPT_EXTS:
        if (ckdir / (name + ext)).is_file():
            return name + ext
    return name


def load_tools() -> dict:
    cfg = dict(DEFAULT_TOOLS)
    if TOOLS_FILE.exists():
        cfg.update(json.loads(TOOLS_FILE.read_text(encoding="utf-8")))
    cfg["base_checkpoint"] = resolve_checkpoint(cfg)
    return cfg


def save_tools(cfg: dict) -> None:
    TOOLS_FILE.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
