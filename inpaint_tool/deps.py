"""외부 프로그램(ComfyUI, kohya sd-scripts, 체크포인트) 설치 여부 점검과 설치 가이드.

원칙: 외부 도구는 설치하지 않는다. 없으면 가이드를 출력하고 종료한다 (require_or_exit).
"""
from __future__ import annotations

import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .settings import TOOLS_FILE, load_tools


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    guide: str = ""


GUIDE_COMFYUI = """\
[ComfyUI 설치 가이드]
* 가장 쉬운 방법: python -m inpaint_tool setup comfyui  (uv 로 이 도구 폴더 안에 ComfyUI 를 자동 구성, Python 3.13)
* 수동 설치:
1. https://github.com/comfyanonymous/ComfyUI/releases 에서 Windows NVIDIA 포터블(7z)을 받습니다.
   (RTX 50 시리즈는 CUDA 12.8 이상 PyTorch가 필요하므로 최신 포터블 빌드를 쓰세요.)
2. 원하는 위치(예: D:\\ComfyUI_windows_portable)에 압축을 풉니다.
3. SDXL 일러스트 계열 체크포인트(.safetensors)를 ComfyUI\\models\\checkpoints\\ 에 넣습니다.
4. run_nvidia_gpu.bat 로 ComfyUI 를 실행해 브라우저에서 http://127.0.0.1:8188 이 열리는지 확인합니다.
5. 이 도구의 설정 파일에 경로를 적습니다: {tools}
   - comfyui_url   : 기본값 그대로(http://127.0.0.1:8188)
   - comfyui_dir   : ...\\ComfyUI_windows_portable\\ComfyUI
   - base_checkpoint: 넣은 체크포인트 파일명
인페인팅은 ComfyUI 기본 노드만 사용하므로 커스텀 노드 설치는 필요 없습니다."""

GUIDE_CHECKPOINT = """\
[SDXL 체크포인트 준비 가이드]
1. 애니/일러스트 계열 SDXL 체크포인트(.safetensors) 하나를 받아 ComfyUI 의 models\\checkpoints\\ 폴더에 넣습니다.
   (배포처 라이선스를 확인하세요. 학습과 인페인팅에 같은 체크포인트를 쓰는 것을 권장합니다.)
2. ComfyUI 를 새로고침하거나 재시작하면 목록에 나타납니다.
3. 설정 파일에 comfyui_dir 와 base_checkpoint(파일명)를 적습니다: {tools}"""

GUIDE_KOHYA = """\
[kohya sd-scripts 설치 가이드 (LoRA 학습용)]
* 가장 쉬운 방법: python -m inpaint_tool setup kohya  (uv 로 이 도구 폴더 안에 sd-scripts 를 자동 구성, Python 3.11)
* 수동 설치:
* kohya_ss(GUI 패키지)를 이미 받았다면: uv 가 설치되어 있을 때 kohya_ss 폴더에서 gui-uv.bat 를 실행하면
  .python-version(3.11)에 맞춰 Python 과 의존성(PyTorch cu128 포함)을 자동 구성합니다.
  이때 kohya_python 은 <kohya_ss>\\.venv\\Scripts\\python.exe, kohya_dir 은 <kohya_ss>\\sd-scripts 입니다.
  (Python 3.13 이상으로 만든 기존 venv 는 지원되지 않으니 쓰지 마세요.)
1. Python 3.10 또는 3.11 을 설치합니다 (예: winget install Python.Python.3.11). 최신 Python(3.13 이상)은 학습 라이브러리가 지원하지 않습니다.
2. git clone https://github.com/kohya-ss/sd-scripts  (예: D:\\kohya\\sd-scripts)
3. 그 폴더에서 가상환경을 만들고 PyTorch 를 CUDA 12.8 이상 빌드로 설치합니다 (RTX 50 시리즈 필수):
     py -3.11 -m venv venv
     venv\\Scripts\\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
     venv\\Scripts\\pip install -r requirements.txt
4. 태깅(WD14)을 쓰려면: venv\\Scripts\\pip install onnx onnxruntime-gpu
5. 설정 파일에 경로를 적습니다: {tools}
   - kohya_dir   : ...\\sd-scripts
   - kohya_python: ...\\sd-scripts\\venv\\Scripts\\python.exe
   - base_checkpoint: 학습 기준 SDXL 체크포인트 파일명 (ComfyUI 의 models\\checkpoints 안 파일이면 ComfyUI 와 공유됩니다)"""


def check_comfyui(cfg: dict | None = None) -> Check:
    cfg = cfg or load_tools()
    url = cfg["comfyui_url"].rstrip("/")
    try:
        with urllib.request.urlopen(url + "/system_stats", timeout=3) as r:
            if r.status == 200:
                return Check("ComfyUI", True, f"{url} 응답 확인")
    except Exception as e:  # noqa: BLE001
        reason = f"{type(e).__name__}"
    else:
        reason = "응답 없음"
    d = cfg.get("comfyui_dir")
    installed = bool(d) and (Path(d) / "main.py").exists()
    managed = installed and bool(cfg.get("comfyui_python")) and Path(cfg["comfyui_python"]).is_file()
    start_hint = ("python -m inpaint_tool comfyui start (또는 UI 의 'ComfyUI 시작' 버튼, 인페인팅 시 자동 시작)"
                  if managed else "ComfyUI 를 직접 실행하세요 (예: run_nvidia_gpu.bat)")
    detail = (f"설치는 확인됨({d}) 그러나 서버({url})가 실행 중이 아닙니다 ({reason}). {start_hint}."
              if installed else f"서버({url})에 연결할 수 없고 comfyui_dir 설정도 없습니다 ({reason}).")
    return Check("ComfyUI", False, detail, GUIDE_COMFYUI.format(tools=TOOLS_FILE))


def check_checkpoint(cfg: dict | None = None) -> Check:
    cfg = cfg or load_tools()
    ck = cfg.get("base_checkpoint", "")
    d = cfg.get("comfyui_dir", "")
    if ck and d and (Path(d) / "models" / "checkpoints" / ck).is_file():
        return Check("체크포인트", True, ck)
    return Check("체크포인트", False,
                 "base_checkpoint / comfyui_dir 설정이 없거나 models/checkpoints 에 파일이 없습니다.",
                 GUIDE_CHECKPOINT.format(tools=TOOLS_FILE))


def check_kohya(cfg: dict | None = None) -> Check:
    cfg = cfg or load_tools()
    kd, kp = cfg.get("kohya_dir", ""), cfg.get("kohya_python", "")
    if kd and kp and (Path(kd) / "sdxl_train_network.py").is_file() and Path(kp).is_file():
        return Check("kohya sd-scripts", True, kd)
    return Check("kohya sd-scripts", False,
                 "kohya_dir/kohya_python 설정이 없거나 sdxl_train_network.py 를 찾을 수 없습니다.",
                 GUIDE_KOHYA.format(tools=TOOLS_FILE))


FEATURES = {
    "train": (check_kohya, check_checkpoint),
    "inpaint": (check_comfyui, check_checkpoint),
}


def check_feature(feature: str, cfg: dict | None = None) -> list[Check]:
    return [fn(cfg) for fn in FEATURES[feature]]


def format_failures(checks: list[Check]) -> str:
    out, seen = [], set()
    for c in checks:
        if c.ok:
            continue
        out.append(f"[NG] {c.name}: {c.detail}")
        if c.guide and c.guide not in seen:
            seen.add(c.guide)
            out.append(c.guide)
    return "\n".join(out)


def require_or_exit(feature: str, cfg: dict | None = None) -> None:
    """필요한 외부 도구가 없으면 설치 가이드를 출력하고 프로세스를 종료한다."""
    checks = check_feature(feature, cfg)
    if all(c.ok for c in checks):
        return
    print(format_failures(checks), file=sys.stderr)
    print("\n외부 도구를 설치/설정한 뒤 다시 실행하세요.", file=sys.stderr)
    sys.exit(2)
