import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inpaint_tool import dataset as ds
from inpaint_tool import deps, train
from inpaint_tool.project import Project

GAME = Path(os.environ.get("GAME_DIR", r"D:\Users\wdjty\Downloads\阿武隈幻桃記【製品版ver.1.1】_한글본"))


def test_hash_grouping_and_repeats():
    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 255, (64, 48, 3), dtype=np.uint8))
    near = base.copy()
    near.putpixel((3, 3), (0, 0, 0))
    other = Image.fromarray(rng.integers(0, 255, (64, 48, 3), dtype=np.uint8))
    g = ds.group_by_hash([ds.dhash(base), ds.dhash(near), ds.dhash(other)], 10)
    assert g[0] == g[1] != g[2]
    assert ds.repeats_for_group(1, 10) == 10 and ds.repeats_for_group(4, 10) == 5 and ds.repeats_for_group(100, 10) == 1


def test_alpha_composite_and_crop(tmp_path):
    im = Image.new("RGBA", (100, 100), (0, 0, 0, 0))
    for x in range(30, 60):
        for y in range(20, 80):
            im.putpixel((x, y), (200, 10, 10, 255))
    f = tmp_path / "a.png"
    im.save(f)
    flat = ds.load_flat_rgb(f)
    assert flat.size == (30, 60) and flat.getpixel((0, 0)) == (200, 10, 10)


@pytest.fixture(scope="module")
def proj(tmp_path_factory):
    if not (GAME / "data" / "System.json").exists():
        pytest.skip("game folder missing")
    p = Project.create(tmp_path_factory.mktemp("d") / "abukuma", GAME, trigger_token="abukuma_style",
                       train_include=["img/pictures/01*/*"])
    p.import_game("img/pictures")
    return p


def test_build_dataset(proj):
    rep = ds.build_dataset(proj)
    assert rep["images"] + len(rep["skipped"]) == len(proj.train_files()) > 50
    # 눈물/홍조 같은 부품 레이어(짧은 변 < 256px)는 제외되어야 한다 (kohya 버킷 0 나누기 방지)
    assert any("G_赤面" in x["rel"] for x in rep["skipped"]) and all(min(x["size"]) < ds.MIN_SIDE for x in rep["skipped"])
    assert all(min(f["size"]) >= ds.MIN_SIDE for f in rep["files"])
    assert 1 <= rep["groups"] <= rep["images"]
    pngs = list(proj.dataset_dir.rglob("*.png"))
    txts = list(proj.dataset_dir.rglob("*.txt"))
    assert len(pngs) == len(txts) == rep["images"]
    assert txts[0].read_text(encoding="utf-8").startswith("abukuma_style")
    assert all(d.name.endswith("_abukuma_style") for d in proj.dataset_dir.iterdir() if d.is_dir())
    # 알파가 있는 스탠딩 CG 는 회색 합성 + 크롭이 적용되어야 한다
    assert all(Image.open(p).mode == "RGB" for p in pngs[:5])


def test_train_command(proj):
    tools = {"kohya_dir": r"D:\k\sd-scripts", "kohya_python": r"D:\k\sd-scripts\venv\Scripts\python.exe",
             "comfyui_dir": r"D:\ComfyUI", "base_checkpoint": "m.safetensors"}
    ds.build_dataset(proj)
    cmd = train.build_train_command(proj, tools)
    j = " ".join(cmd)
    assert "sdxl_train_network.py" in j and "--network_train_unet_only" in j and "--enable_bucket" in j
    assert cmd[cmd.index("--output_name") + 1].endswith("_style")
    epochs = int(cmd[cmd.index("--max_train_epochs") + 1])
    rep = ds.json.loads((proj.dataset_dir / "dataset_report.json").read_text(encoding="utf-8")) if hasattr(ds, "json") else None
    assert epochs >= 1 and abs(epochs * rep["total_repeated"] - 2000) < rep["total_repeated"]
    assert "tag_images_by_wd14_tagger.py" in " ".join(train.build_wd14_command(proj, tools))


def test_validate_dataset_rejects_tiny_images(tmp_path):
    d = tmp_path / "ds" / "10_tok"
    d.mkdir(parents=True)
    Image.new("RGB", (512, 512)).save(d / "0001.png")
    train.validate_dataset(tmp_path / "ds")  # 정상
    Image.new("RGB", (131, 17)).save(d / "0002.png")
    with pytest.raises(ValueError) as e:
        train.validate_dataset(tmp_path / "ds")
    assert "0002.png" in str(e.value) and "데이터셋 생성" in str(e.value)


def test_run_streaming_forces_utf8_child(monkeypatch):
    """콘솔 코드페이지가 cp949 여도 자식 프로세스가 일본어/한자 로그를 출력할 수 있어야 한다 (kohya 크래시 회귀)."""
    import sys
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    code = "import sys; print(sys.stdout.encoding); print('総学習ステップ数: \\u6570')"
    lines = list(train.run_streaming([sys.executable, "-c", code]))
    assert lines[0].lower().replace("_", "-") == "utf-8" and lines[1] == "総学習ステップ数: 数"


def test_epochs_for():
    assert train.epochs_for(200, 1, 2000) == 10 and train.epochs_for(5, 1, 2000) == 400


def test_deps_report_missing(tmp_path, capsys):
    cfg = {"comfyui_url": "http://127.0.0.1:1", "comfyui_dir": "", "kohya_dir": "", "kohya_python": "",
           "base_checkpoint": ""}
    train_checks = deps.check_feature("train", cfg)
    assert not any(c.ok for c in train_checks)
    msg = deps.format_failures(train_checks)
    assert "kohya sd-scripts 설치 가이드" in msg and "cu128" in msg
    with pytest.raises(SystemExit) as e:
        deps.require_or_exit("inpaint", cfg)
    assert e.value.code == 2
    assert "ComfyUI 설치 가이드" in capsys.readouterr().err
