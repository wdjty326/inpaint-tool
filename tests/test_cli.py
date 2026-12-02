import json
import os
from pathlib import Path

import pytest

from inpaint_tool import settings
from inpaint_tool.__main__ import main

GAME = Path(os.environ.get("GAME_DIR", r"D:\Users\wdjty\Downloads\阿武隈幻桃記【製品版ver.1.1】_한글본"))


@pytest.fixture(autouse=True)
def empty_tools(tmp_path, monkeypatch):
    """실제 tools.json 이 설치된 외부 도구를 가리켜도, 테스트가 학습/생성을 실행하지 않게 격리한다."""
    f = tmp_path / "tools.json"
    f.write_text(json.dumps({"comfyui_url": "http://127.0.0.1:1"}))
    monkeypatch.setattr(settings, "TOOLS_FILE", f)


@pytest.mark.skipif(not (GAME / "data" / "System.json").exists(), reason="game folder missing")
def test_cli_init_import_dataset_export(tmp_path, capsys):
    proj = str(tmp_path / "p")
    assert main(["init", proj, str(GAME), "--token", "abukuma_style"]) == 0
    assert main(["import", proj, "--subdir", "img/pictures/01立ち絵_久遠"]) == 0
    assert "복호화" in capsys.readouterr().out
    assert main(["dataset", proj, "--train", "img/pictures/01*/*"]) == 0
    assert (Path(proj) / "dataset" / "dataset_report.json").exists()
    assert main(["export", proj]) == 0  # 확정 결과가 없으면 아무것도 출력하지 않는다


def test_cli_train_exits_with_guide_when_kohya_missing(tmp_path, capsys):
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / "project.json").write_text(json.dumps({"game_dir": str(tmp_path)}))
    with pytest.raises(SystemExit) as e:
        main(["train", str(proj)])
    assert e.value.code == 2
    assert "kohya sd-scripts 설치 가이드" in capsys.readouterr().err


def test_cli_check_reports_failure(capsys):
    assert main(["check", "inpaint"]) == 2
    out = capsys.readouterr().out
    assert "ComfyUI 설치 가이드" in out
