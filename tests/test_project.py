import hashlib
import io
import os
import shutil
from pathlib import Path

import pytest
from PIL import Image

from inpaint_tool import rpgm_crypto as rc
from inpaint_tool.project import Project

GAME = Path(os.environ.get("GAME_DIR", r"D:\Users\wdjty\Downloads\阿武隈幻桃記【製品版ver.1.1】_한글본"))
pytestmark = pytest.mark.skipif(not (GAME / "data" / "System.json").exists(), reason="game folder missing")


@pytest.fixture(scope="module")
def proj(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    p = Project.create(root / "abukuma", GAME, trigger_token="abukuma_style")
    r = p.import_game("img/pictures")
    assert r["imported"] > 100
    assert r["skipped"] == [], r["skipped"][:3]
    return p


def test_import_and_select(proj):
    files = proj.manifest["files"]
    assert any("EV01_01" in k for k in files)
    sel = proj.select(["img/pictures/01*/*"])
    assert len(sel) > 50
    assert all(proj.source_path(r).exists() for r in sel)


def test_unchanged_results_export_pixel_identical(proj):
    rels = proj.select(["img/pictures/EV01_01/*"])[:3]
    for r in rels:
        dst = proj.result_path(r)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(proj.source_path(r), dst)
    out = proj.export(rels)
    assert out["rejected"] == [] and len(out["written"]) == len(rels)
    key = rc.load_key(proj.content_root)
    for r in rels:
        enc = (proj.output_dir / r).read_bytes()
        assert rc.is_encrypted(enc[:16])
        assert enc[:16] == (proj.content_root / r).read_bytes()[:16]  # 원본 헤더 보존
        a = Image.open(io.BytesIO(rc.decrypt(enc, key)))
        b = Image.open(proj.source_path(r))
        assert a.size == b.size and a.tobytes() == b.tobytes()


def test_export_rejects_size_mismatch(proj):
    rel = proj.select(["img/pictures/EV01_01/*"])[5]
    res = proj.result_path(rel)
    res.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (10, 10)).save(res)
    out = proj.export([rel])
    assert out["written"] == [] and "해상도" in out["rejected"][0][1]


def test_game_folder_untouched(proj):
    some = next((GAME / "img" / "pictures" / "EV01_01").glob("*.png_"))
    rel = some.relative_to(GAME).as_posix()
    assert hashlib.sha256(some.read_bytes()).hexdigest() == proj.manifest["files"][rel]["sha256"]


def test_apply_and_restore_on_game_copy(proj, tmp_path):
    """게임 폴더 복제본에서 적용 -> 복원 왕복 (실제 게임 폴더는 건드리지 않음)."""
    game2 = tmp_path / "game"
    (game2 / "data").mkdir(parents=True)
    shutil.copy2(GAME / "data" / "System.json", game2 / "data" / "System.json")
    rel = proj.select(["img/pictures/EV01_01/*"])[0]
    (game2 / rel).parent.mkdir(parents=True)
    shutil.copy2(GAME / rel, game2 / rel)
    orig = (game2 / rel).read_bytes()
    p2 = Project.create(tmp_path / "p2", game2)
    p2.manifest = proj.manifest
    p2.output_dir.joinpath(rel).parent.mkdir(parents=True, exist_ok=True)
    p2.output_dir.joinpath(rel).write_bytes(b"RPGMV" + b"\0" * 11 + b"changed")
    assert p2.apply_to_game()["applied"] == [rel]
    assert (game2 / rel).read_bytes() != orig
    p2.restore_from_backup()
    assert (game2 / rel).read_bytes() == orig
