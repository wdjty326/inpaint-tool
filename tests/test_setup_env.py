import json
import socket
import sys
import textwrap

import pytest

from inpaint_tool import comfy_proc, settings, setup_env


@pytest.fixture()
def tools(tmp_path, monkeypatch):
    f = tmp_path / "tools.json"
    f.write_text(json.dumps({"comfyui_url": "http://127.0.0.1:1"}))
    monkeypatch.setattr(settings, "TOOLS_FILE", f)
    return f


def test_plan_versions_and_index(tmp_path):
    plan = setup_env.build_plan(["comfyui", "kohya"], tmp_path)
    cmds = [" ".join(s.cmd) for s in plan]
    venvs = [c for c in cmds if c.startswith("uv venv")]
    assert any("--python 3.13" in c and "comfyui" in c for c in venvs)
    assert any("--python 3.11" in c and "sd-scripts" in c for c in venvs)
    torch_cmds = [c for c in cmds if "torch" in c and "install" in c]
    assert any("comfyui" in c and "cu130" in c for c in torch_cmds)       # ComfyUI: CUDA 13.0 빌드
    assert any("sd-scripts" in c and "cu128" in c for c in torch_cmds)    # kohya: 공식 권장 cu128
    assert all(("cu130" in c) != ("cu128" in c) for c in torch_cmds)
    assert any("onnxruntime-gpu" in c for c in cmds)
    assert [s.verify for s in plan if s.verify].count("CUDA_AVAILABLE=True") == 2
    with pytest.raises(setup_env.SetupError):
        setup_env.build_plan(["nope"], tmp_path)


def test_missing_prerequisites_reports_guide(tmp_path):
    with pytest.raises(setup_env.SetupError) as e:
        list(setup_env.run_setup(["comfyui"], tmp_path, which=lambda n: None))
    assert "winget install --id=astral-sh.uv" in str(e.value) and "Git.Git" in str(e.value)


def fake_runner(calls, cuda=True):
    def run(cmd, cwd):
        calls.append(cmd)
        if cmd[:2] == ["git", "clone"]:  # clone 흉내: 마커 파일 생성
            root = __import__("pathlib").Path(cmd[-1])
            root.mkdir(parents=True)
            (root / ("main.py" if "ComfyUI" in cmd[-2] else "train_network.py")).write_text("")
            (root / "models" / "checkpoints").mkdir(parents=True, exist_ok=True)
        elif cmd[:2] == ["uv", "venv"]:
            py = setup_env.venv_python(__import__("pathlib").Path(cmd[-1]))
            py.parent.mkdir(parents=True)
            py.write_text("")
        elif "-c" in cmd and "torch" in cmd[-1]:
            yield f"CUDA_AVAILABLE={cuda}"
            yield "GPU=Fake"
        elif "-c" in cmd:
            yield "LIBS_OK"
        yield "ok"
    return run


def test_run_setup_updates_tools_and_is_idempotent(tmp_path, tools):
    rt = tmp_path / "rt"
    calls = []
    out = list(setup_env.run_setup(["comfyui", "kohya"], rt, runner=fake_runner(calls), which=lambda n: n))
    assert out[-1] == "완료"
    cfg = settings.load_tools()
    assert cfg["comfyui_dir"].endswith("rt/comfyui") and cfg["comfyui_url"].endswith(":8288")
    assert cfg["comfyui_python"].endswith(".venv/Scripts/python.exe") or cfg["comfyui_python"].endswith(".venv/bin/python")
    assert cfg["kohya_dir"].endswith("rt/sd-scripts") and cfg["kohya_python"]
    assert any("체크포인트" in ln for ln in out)  # 체크포인트가 없으면 안내
    n_first = len(calls)
    # 체크포인트 1개를 넣으면 재실행 시 자동 인식, 이미 끝난 clone/venv 는 건너뜀
    (rt / "comfyui" / "models" / "checkpoints" / "m.safetensors").write_bytes(b"x")
    calls.clear()
    out2 = list(setup_env.run_setup(["comfyui"], rt, runner=fake_runner(calls), which=lambda n: n))
    assert not any(c[:2] in (["git", "clone"], ["uv", "venv"]) for c in calls) and len(calls) < n_first
    assert settings.load_tools()["base_checkpoint"] == "m.safetensors"
    assert out2[-1] == "완료"


def test_cuda_false_fails_with_hint(tmp_path, tools):
    with pytest.raises(setup_env.SetupError) as e:
        list(setup_env.run_setup(["comfyui"], tmp_path / "rt", runner=fake_runner([], cuda=False), which=lambda n: n))
    assert "CUDA_AVAILABLE=True" in str(e.value) and "PyTorch" in str(e.value)


def test_optional_step_failure_continues(tmp_path, tools):
    base = fake_runner([])

    def runner(cmd, cwd):
        if "onnxruntime-gpu" in cmd:
            raise RuntimeError("no wheel")
        yield from base(cmd, cwd)

    out = list(setup_env.run_setup(["kohya"], tmp_path / "rt", runner=runner, which=lambda n: n))
    assert any("선택 단계 실패" in ln for ln in out) and out[-1] == "완료"


def test_comfy_proc_starts_managed_server_and_stops(tmp_path, monkeypatch):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    d = tmp_path / "comfy"
    d.mkdir()
    (d / "main.py").write_text(textwrap.dedent("""
        import sys
        from http.server import BaseHTTPRequestHandler, HTTPServer
        port = int(sys.argv[sys.argv.index("--port") + 1])
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"{}")
        HTTPServer(("127.0.0.1", port), H).serve_forever()
    """))
    monkeypatch.setattr(settings, "APP_ROOT", tmp_path)  # 로그 위치 격리
    cfg = {"comfyui_url": f"http://127.0.0.1:{port}", "comfyui_dir": str(d), "comfyui_python": sys.executable}
    assert comfy_proc.is_managed(cfg)
    try:
        assert "시작했습니다" in comfy_proc.ensure_running(cfg, timeout=30)
        assert "이미 실행 중" in comfy_proc.ensure_running(cfg, timeout=5)
    finally:
        comfy_proc.stop()
    assert comfy_proc._proc is None


def test_comfy_proc_unmanaged_does_nothing():
    cfg = {"comfyui_url": "http://127.0.0.1:1", "comfyui_dir": "", "comfyui_python": ""}
    assert "자동 구성된" in comfy_proc.ensure_running(cfg)
