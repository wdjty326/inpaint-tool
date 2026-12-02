"""setup 으로 구성한 ComfyUI 서버의 시작/종료/상태 관리.

- ensure_running(): 인페인팅 시 필요하면 자동 시작. 앱 프로세스가 끝나면 함께 종료(atexit).
- start(detached=True): 이 프로세스가 끝나도 계속 실행 (CLI `comfyui start`). pid 는 runtime/comfyui.pid 에 기록.
- stop(): 이 프로세스가 띄운 서버 종료.  stop_by_pidfile(): 분리 실행한 서버 종료.
"""
from __future__ import annotations

import atexit
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

from . import settings
from .comfy import ComfyClient

_proc: subprocess.Popen | None = None


def _runtime() -> Path:
    return settings.APP_ROOT / "runtime"


def pidfile() -> Path:
    return _runtime() / "comfyui.pid"


def log_path() -> Path:
    return _runtime() / "logs" / "comfyui.log"


def is_managed(cfg: dict) -> bool:
    py, d = cfg.get("comfyui_python", ""), cfg.get("comfyui_dir", "")
    return bool(py and d and Path(py).is_file() and (Path(d) / "main.py").is_file())


def command(cfg: dict) -> list[str]:
    port = urlparse(cfg["comfyui_url"]).port or 8188
    return [cfg["comfyui_python"], "main.py", "--listen", "127.0.0.1", "--port", str(port), "--disable-auto-launch"]


def status(cfg: dict | None = None) -> str:
    cfg = cfg or settings.load_tools()
    alive = ComfyClient(cfg["comfyui_url"]).alive()
    kind = "자동 구성" if is_managed(cfg) else "외부/미구성"
    return f"{'실행 중' if alive else '꺼져 있음'} - {cfg['comfyui_url']} ({kind})"


def start(cfg: dict | None = None, timeout: float = 240.0, detached: bool = False) -> str:
    """서버가 응답하면 그대로 두고, 아니고 setup 으로 구성된 것이면 띄운다. 상태 메시지를 돌려준다."""
    global _proc
    cfg = cfg or settings.load_tools()
    url = cfg["comfyui_url"]
    client = ComfyClient(url)
    if client.alive():
        return "이미 실행 중인 ComfyUI 를 사용합니다."
    if not is_managed(cfg):
        return "자동 구성된 ComfyUI 가 아닙니다 (직접 실행해야 합니다)."
    log_path().parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path(), "ab")
    flags = 0
    if detached and os.name == "nt":
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    proc = subprocess.Popen(command(cfg), cwd=cfg["comfyui_dir"], stdout=log, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, creationflags=flags)
    pidfile().write_text(str(proc.pid))
    if not detached:
        _proc = proc
        atexit.register(stop)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            pidfile().unlink(missing_ok=True)
            raise RuntimeError(f"ComfyUI 가 시작 직후 종료되었습니다. 로그: {log_path()}")
        if client.alive():
            return f"ComfyUI 를 시작했습니다 (포트 {urlparse(url).port}, pid {proc.pid})."
        time.sleep(1.0)
    _kill_tree(proc.pid)
    pidfile().unlink(missing_ok=True)
    raise RuntimeError(f"ComfyUI 시작 시간 초과. 로그: {log_path()}")


def ensure_running(cfg: dict | None = None, timeout: float = 240.0) -> str:
    return start(cfg, timeout, detached=False)


def _kill_tree(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
    else:
        try:
            os.kill(pid, 15)
        except OSError:
            pass


def stop() -> None:
    """이 프로세스가 띄운 서버를 종료한다."""
    global _proc
    if _proc is not None and _proc.poll() is None:
        _kill_tree(_proc.pid)
        try:
            _proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            _proc.kill()
    _proc = None
    pidfile().unlink(missing_ok=True)


def stop_by_pidfile() -> str:
    """분리 실행한(또는 다른 프로세스가 띄운) 자동 구성 서버를 pid 파일로 종료한다."""
    if not pidfile().exists():
        return "종료할 자동 구성 ComfyUI 가 없습니다 (pid 파일 없음)."
    try:
        pid = int(pidfile().read_text().strip())
    except ValueError:
        pidfile().unlink(missing_ok=True)
        return "pid 파일이 손상되어 삭제했습니다."
    _kill_tree(pid)
    pidfile().unlink(missing_ok=True)
    return f"ComfyUI 를 종료했습니다 (pid {pid})."
