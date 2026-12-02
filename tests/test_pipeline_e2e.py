"""입수 -> 마스크 -> (모의 ComfyUI) 인페인팅 -> 재암호화 -> 복호화 검증 end-to-end 테스트."""
import io
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inpaint_tool import inpaint as ip
from inpaint_tool import mask as mk
from inpaint_tool import rpgm_crypto as rc
from inpaint_tool.comfy import ComfyClient, build_inpaint_workflow
from inpaint_tool.project import Project
from mock_comfy import FILL, MockComfy
from test_mask import synth_mosaic

GAME = Path(os.environ.get("GAME_DIR", r"D:\Users\wdjty\Downloads\阿武隈幻桃記【製品版ver.1.1】_한글본"))


@pytest.fixture()
def comfy():
    m = MockComfy()
    yield m
    m.close()


def test_client_basics(comfy):
    c = ComfyClient(comfy.url)
    assert c.alive()
    assert c.list_checkpoints() == ["m.safetensors"] and c.list_loras() == ["style.safetensors"]


def test_workflow_structure():
    wf = build_inpaint_workflow(ckpt="m", image_name="i.png", mask_name="m.png", positive="p", negative="n",
                                seed=1, lora="l.safetensors")
    assert wf["8"]["inputs"]["model"] == ["2", 0] and wf["3"]["inputs"]["clip"] == ["2", 1]
    assert wf["7"]["inputs"]["vae"] == ["1", 2]
    wf2 = build_inpaint_workflow(ckpt="m", image_name="i.png", mask_name="m.png", positive="p", negative="n", seed=1)
    assert "2" not in wf2 and wf2["8"]["inputs"]["model"] == ["1", 0]


@pytest.mark.skipif(not (GAME / "data" / "System.json").exists(), reason="game folder missing")
def test_end_to_end(comfy, tmp_path):
    proj = Project.create(tmp_path / "abukuma", GAME, trigger_token="abukuma_style")
    proj.import_game("img/pictures/EV01_01")
    rel = next(r for r in proj.select(["img/pictures/EV01_01/*"]) if min(proj.manifest["files"][r]["size"]) > 600)
    src_im = Image.open(proj.source_path(rel))
    rgb, alpha = ip.split_rgba(src_im)

    # 1) 합성 모자이크를 입힌 '모자이크 CG' 를 만든다
    p, ox, oy = 12, 5, 7
    h, w = rgb.shape[:2]
    by0, bx0 = (h // 3) // p, (w // 3) // p
    mosaic_rgb, gt = synth_mosaic(rgb, p, ox, oy, (by0, bx0, by0 + 20, bx0 + 25))

    # 2) 수동 마스크 -> 시그니처 -> 자동 탐지
    sig = mk.estimate_signature(mosaic_rgb, mk.expand_mask(gt, p) > 0.5)
    assert sig["p"] == p
    det, _ = mk.detect_mosaic(mosaic_rgb, sig)
    assert (det & gt).sum() / gt.sum() > 0.8

    # 3) 모의 ComfyUI 로 인페인팅 (후보 2장)
    mosaic_im = Image.fromarray(np.dstack([mosaic_rgb, alpha]) if alpha is not None else mosaic_rgb)
    s = ip.InpaintSettings(ckpt="m.safetensors", lora="style.safetensors", grow_px=p // 2, feather_px=4,
                           seeds=[11, 22])
    cands = ip.inpaint_candidates(ComfyClient(comfy.url), mosaic_im, det, s)
    assert len(cands) == 2 and all(c.size == src_im.size for c in cands)
    res = np.array(cands[0])
    out_rgb = res[..., :3]
    far = ~mk.expand_mask(det, s.grow_px, s.feather_px).astype(bool)  # 마스크/페더 밖은 원본 유지
    far = mk.expand_mask(det, s.grow_px + s.feather_px * 4, 0) == 0
    assert np.array_equal(out_rgb[far], mosaic_rgb[far])
    core = mk.expand_mask(det, 0, 0) > 0.99
    assert (np.abs(out_rgb[core].astype(int) - np.array(FILL)).sum(1) < 30).mean() > 0.9
    if alpha is not None:
        assert np.array_equal(res[..., 3], alpha)
    # 업로드/워크플로: 크롭이 전체 이미지보다 작고 8의 배수 해상도
    up = Image.open(io.BytesIO(comfy.uploads["mi_image.png"]))
    assert up.size[0] % 8 == 0 and up.size[1] % 8 == 0
    assert comfy.workflows[0]["1"]["inputs"]["ckpt_name"] == "m.safetensors"

    # 4) 결과 확정 -> 재암호화 -> 복호화 검증
    dst = proj.result_path(rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cands[0].save(dst)
    out = proj.export([rel])
    assert out["rejected"] == [] and out["written"] == [rel]
    enc = (proj.output_dir / rel).read_bytes()
    assert enc[:16] == (GAME / rel).read_bytes()[:16]
    dec = Image.open(io.BytesIO(rc.decrypt(enc, rc.load_key(proj.content_root))))
    assert dec.size == src_im.size and np.array_equal(np.array(dec), np.array(cands[0]))
    # 게임 폴더 원본은 그대로
    assert (GAME / rel).read_bytes() != enc
