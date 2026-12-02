"""외부 도구 자동 구성: uv 로 이 도구 폴더(runtime/) 안에 ComfyUI 와 kohya sd-scripts 를 격리 설치한다.

- ComfyUI  : Python 3.13 venv + PyTorch(cu130) + requirements   -> runtime/comfyui
- sd-scripts: Python 3.11 venv + PyTorch(cu128) + requirements   -> runtime/sd-scripts
- 시스템 Python 과 기존에 설치된 ComfyUI/kohya_ss 는 건드리지 않는다.
- 설치는 이 모듈의 run_setup()(CLI `setup`, UI 버튼)을 사용자가 직접 실행했을 때만 일어난다.
- 체크포인트는 설치하지 않는다 (runtime/comfyui/models/checkpoints 에 사용자가 직접 넣는다).
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

from . import settings
from .train import run_streaming

RUNTIME = settings.APP_ROOT / "runtime"
# RTX 50(Blackwell): ComfyUI 는 PyTorch CUDA 13.0 이상 빌드를 권장(미만이면 성능 경고)하고, kohya 는 cu128 이 공식 권장이다.
TORCH_INDEX = {"comfyui": "https://download.pytorch.org/whl/cu130", "kohya": "https://download.pytorch.org/whl/cu128"}
COMFY_REPO = "https://github.com/comfyanonymous/ComfyUI"
KOHYA_REPO = "https://github.com/kohya-ss/sd-scripts"
COMFY_PY = "3.13"
KOHYA_PY = "3.11"
COMFY_PORT = 8288   # 기존에 사용자가 띄운 ComfyUI(8188)와 충돌하지 않도록 다른 포트
COMPONENTS = ("comfyui", "kohya")

VERIFY_CODE = (
    "import torch;print('CUDA_AVAILABLE=%s' % torch.cuda.is_available());"
    "print('TORCH=' + torch.__version__);"
    "print('GPU=' + (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'))"
)
VERIFY_KOHYA_EXTRA = "import accelerate, transformers, diffusers;print('LIBS_OK')"

GUIDE_PREREQ = {
    "uv": "uv 설치: winget install --id=astral-sh.uv -e  (또는 https://astral.sh/uv)",
    "git": "git 설치: winget install --id=Git.Git -e  (또는 https://git-scm.com)",
}


class SetupError(Exception):
    pass


@dataclass
class Step:
    component: str
    title: str
    cmd: list[str]
    cwd: Path | None = None
    optional: bool = False       # 실패해도 계속 진행 (예: WD14 태깅용 onnx)
    skip_if: Callable[[], bool] | None = None
    verify: str = ""             # 출력에 이 문자열이 있어야 성공으로 본다


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def missing_prerequisites(which=shutil.which) -> list[str]:
    return [n for n in ("uv", "git") if not which(n)]


def comfy_dir(runtime: Path = RUNTIME) -> Path:
    return runtime / "comfyui"


def kohya_dir(runtime: Path = RUNTIME) -> Path:
    return runtime / "sd-scripts"


def build_plan(components: Iterable[str], runtime: Path = RUNTIME) -> list[Step]:
    steps: list[Step] = []
    for comp in components:
        if comp not in COMPONENTS:
            raise SetupError(f"알 수 없는 구성요소: {comp} (가능: {', '.join(COMPONENTS)})")
        if comp == "comfyui":
            root, pyver, marker = comfy_dir(runtime), COMFY_PY, "main.py"
            repo, reqs = COMFY_REPO, ["-r", "requirements.txt"]
            torch_pkgs = ["torch", "torchvision", "torchaudio"]
        else:
            root, pyver, marker = kohya_dir(runtime), KOHYA_PY, "train_network.py"
            repo, reqs = KOHYA_REPO, ["-r", "requirements.txt"]
            torch_pkgs = ["torch", "torchvision"]
        venv = root / ".venv"
        py = str(venv_python(venv))
        steps += [
            Step(comp, f"{comp}: 소스 받기 (git clone)", ["git", "clone", "--depth", "1", repo, str(root)],
                 skip_if=lambda m=root / marker: m.exists()),
            Step(comp, f"{comp}: Python {pyver} 가상환경 생성 (uv)", ["uv", "venv", "--python", pyver, str(venv)],
                 skip_if=lambda p=venv_python(venv): p.exists()),
            Step(comp, f"{comp}: PyTorch({TORCH_INDEX[comp].rsplit('/', 1)[1]}) 설치",
                 ["uv", "pip", "install", "--python", py, *torch_pkgs, "--index-url", TORCH_INDEX[comp]]),
            Step(comp, f"{comp}: 의존성 설치", ["uv", "pip", "install", "--python", py, *reqs], cwd=root),
        ]
        if comp == "kohya":
            steps.append(Step(comp, "kohya: WD14 태깅용 onnx 설치 (선택)",
                              ["uv", "pip", "install", "--python", py, "onnx", "onnxruntime-gpu"], optional=True))
        steps.append(Step(comp, f"{comp}: 동작 검증 (CUDA)", [py, "-c", VERIFY_CODE], verify="CUDA_AVAILABLE=True"))
        if comp == "kohya":
            steps.append(Step(comp, "kohya: 라이브러리 검증", [py, "-c", VERIFY_KOHYA_EXTRA], cwd=root, verify="LIBS_OK"))
    return steps


def _tools_update(components: Iterable[str], runtime: Path) -> dict:
    cfg = settings.load_tools()
    if "comfyui" in components:
        cfg["comfyui_dir"] = comfy_dir(runtime).as_posix()
        cfg["comfyui_python"] = venv_python(comfy_dir(runtime) / ".venv").as_posix()
        cfg["comfyui_url"] = f"http://127.0.0.1:{COMFY_PORT}"
    if "kohya" in components:
        cfg["kohya_dir"] = kohya_dir(runtime).as_posix()
        cfg["kohya_python"] = venv_python(kohya_dir(runtime) / ".venv").as_posix()
    if not cfg.get("base_checkpoint"):
        found = detect_checkpoints(Path(cfg["comfyui_dir"])) if cfg.get("comfyui_dir") else []
        if len(found) == 1:
            cfg["base_checkpoint"] = found[0]
    settings.save_tools(cfg)
    return cfg


def detect_checkpoints(comfyui_dir: Path) -> list[str]:
    d = Path(comfyui_dir) / "models" / "checkpoints"
    return sorted(p.name for p in d.glob("*.safetensors")) if d.is_dir() else []


def run_setup(components: Iterable[str], runtime: Path = RUNTIME,
              runner: Callable[[list[str], Path | None], Iterator[str]] | None = None,
              which=shutil.which) -> Iterator[str]:
    """계획의 각 단계를 실행하며 로그를 한 줄씩 돌려준다. 실패 시 SetupError."""
    components = list(components)
    miss = missing_prerequisites(which)
    if miss:
        raise SetupError("먼저 설치가 필요합니다:\n" + "\n".join(GUIDE_PREREQ[m] for m in miss))
    runner = runner or (lambda cmd, cwd: run_streaming(cmd, cwd=cwd))
    runtime.mkdir(parents=True, exist_ok=True)
    plan = build_plan(components, runtime)
    for i, st in enumerate(plan, 1):
        yield f"[{i}/{len(plan)}] {st.title}"
        if st.skip_if and st.skip_if():
            yield "  이미 완료되어 건너뜁니다."
            continue
        seen: list[str] = []
        try:
            for line in runner(st.cmd, st.cwd):
                seen.append(line)
                yield "  " + line
        except Exception as e:  # noqa: BLE001
            if st.optional:
                yield f"  (선택 단계 실패, 계속 진행) {e}"
                continue
            raise SetupError(f"{st.title} 실패: {e}") from e
        if st.verify and not any(st.verify in ln for ln in seen):
            hint = ""
            if st.verify == "CUDA_AVAILABLE=True":
                hint = " (GPU 드라이버와 PyTorch CUDA 빌드(RTX 50 은 cu128 이상)를 확인하세요. 설치된 PyTorch 가 GPU 를 인식하지 못합니다)"
            raise SetupError(f"{st.title} 실패: 기대한 출력 '{st.verify}' 이(가) 없습니다.{hint}")
    cfg = _tools_update(components, runtime)
    yield "tools.json 을 갱신했습니다."
    if "comfyui" in components and not cfg.get("base_checkpoint"):
        yield (f"다음 단계: SDXL 체크포인트(.safetensors)를 {comfy_dir(runtime) / 'models' / 'checkpoints'} 에 넣고 "
               "tools.json 의 base_checkpoint 에 파일명을 적으세요 (파일이 1개면 자동 인식됩니다).")
    yield "완료"
