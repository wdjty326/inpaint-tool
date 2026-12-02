"""Session 로직(반자동 마스크 루프, 모의 ComfyUI 인페인팅)과 Gradio UI 구성 스모크 테스트."""
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inpaint_tool import settings
from inpaint_tool.session import Session
from mock_comfy import MockComfy
from test_mask import synth_mosaic

GAME = Path(os.environ.get("GAME_DIR", r"D:\Users\wdjty\Downloads\阿武隈幻桃記【製品版ver.1.1】_한글본"))
needs_game = pytest.mark.skipif(not (GAME / "data" / "System.json").exists(), reason="game folder missing")


@needs_game
def test_semi_auto_loop_and_generate(tmp_path, monkeypatch):
    mock = MockComfy()
    try:
        comfy_dir = tmp_path / "comfy"
        (comfy_dir / "models" / "checkpoints").mkdir(parents=True)
        (comfy_dir / "main.py").write_text("")
        (comfy_dir / "models" / "checkpoints" / "m.safetensors").write_bytes(b"x")
        tools = tmp_path / "tools.json"
        tools.write_text(json.dumps({"comfyui_url": mock.url, "comfyui_dir": str(comfy_dir),
                                     "base_checkpoint": "m.safetensors"}))
        monkeypatch.setattr(settings, "TOOLS_FILE", tools)

        s = Session()
        s.open_project(str(tmp_path / "proj"), str(GAME), "abukuma_style")
        s.import_game("img/pictures/EV01_02")
        msg, tr, tg = s.set_selection("img/pictures/EV01_02/*", "img/pictures/EV01_02/*")
        tg = [r for r in tg if min(s.project.manifest["files"][r]["size"]) > 600][:3]
        assert len(tg) >= 2

        # 대상 CG 들을 서로 다른 위치/격자의 합성 모자이크 CG 로 교체한다 (source 를 덮어써서 '모자이크 CG' 로 취급)
        p = 12
        gts = []
        for k, rel in enumerate(tg):
            img, _ = s.load_target(rel)
            h, w = img.shape[:2]
            by0, bx0 = (h // 4) // p + k, (w // 4) // p + 2 * k
            out, gt = synth_mosaic(img, p, 3 + k, 5 + k, (by0, bx0, by0 + 18, bx0 + 22))
            Image.fromarray(out).save(s.project.source_path(rel))
            gts.append(gt)

        # 첫 이미지: 수동 마스크(넉넉하게) -> 시그니처
        from inpaint_tool import mask as mk
        manual = mk.expand_mask(gts[0], p) > 0.5
        val = s.editor_value(s.load_target(tg[0])[0], manual)
        assert np.array_equal(s.editor_to_mask(val, manual.shape), manual)
        sig = s.learn_signature(tg[0], manual)
        assert sig["p"] == p

        # 이후: 자동 제안이 정답과 크게 겹쳐야 한다
        for rel, gt in zip(tg[1:], gts[1:]):
            r = s.propose(rel)
            assert r["source"] == "detected"
            assert (r["mask"] & gt).sum() / gt.sum() > 0.8
            s.accept_mask(rel, r["mask"])

        # 인페인팅 (모의 ComfyUI)
        st = s.settings_from_ui("1girl", 0.85, 0.8, 20, 6.0, 2, 7)
        assert st.grow_px >= 4 and st.positive.startswith("abukuma_style")
        cands = s.generate(tg[1], s.load_target(tg[1])[1], st)
        assert len(cands) == 2
        assert "확정" in s.confirm(tg[1], cands[0])
        assert s.project.result_path(tg[1]).exists()
        out = s.project.export()
        assert out["written"] == [tg[1]] and out["rejected"] == []
    finally:
        mock.close()


def test_generate_without_comfyui_reports_guide(tmp_path, monkeypatch):
    tools = tmp_path / "tools.json"
    tools.write_text(json.dumps({"comfyui_url": "http://127.0.0.1:1"}))
    monkeypatch.setattr(settings, "TOOLS_FILE", tools)
    s = Session()
    s.project = type("P", (), {})()  # generate 는 점검에서 먼저 실패해야 한다
    with pytest.raises(RuntimeError) as e:
        s.generate("x", np.zeros((8, 8), bool), None)
    assert "ComfyUI 설치 가이드" in str(e.value)


def test_ui_builds_and_serves():
    import socket

    import app
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    demo = app.build_ui()
    demo.launch(prevent_thread_lock=True, server_name="127.0.0.1", server_port=port, inbrowser=False)
    try:
        url = demo.local_url
        with urllib.request.urlopen(url, timeout=10) as r:
            assert r.status == 200
    finally:
        demo.close()
