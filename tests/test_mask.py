"""블록 모자이크 탐지 테스트: 게임 CG 에 합성 모자이크를 입혀 정답과 비교한다."""
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inpaint_tool import mask as mk

SRC = Path(os.environ.get("MOSAIC_TEST_SRC", ""))  # 선택: 복호화된 CG 폴더


def synth_mosaic(img: np.ndarray, p: int, ox: int, oy: int, rect):
    """그리드(ox,oy) 정렬된 rect=(블록 y0,x0,y1,x1) 영역에 p 블록 모자이크를 적용. GT 마스크 반환."""
    h, w = img.shape[:2]
    out = img.copy()
    gt = np.zeros((h, w), bool)
    by0, bx0, by1, bx1 = rect
    for by in range(by0, by1):
        for bx in range(bx0, bx1):
            y0, x0 = oy + by * p, ox + bx * p
            y1, x1 = min(y0 + p, h), min(x0 + p, w)
            if y0 < 0 or x0 < 0 or y1 <= y0 or x1 <= x0:
                continue
            out[y0:y1, x0:x1] = img[y0:y1, x0:x1].reshape(-1, 3).mean(0).astype(np.uint8)
            gt[y0:y1, x0:x1] = True
    return out, gt


def iou(a, b):
    return (a & b).sum() / max(1, (a | b).sum())


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    from inpaint_tool.project import Project
    game = Path(os.environ.get("GAME_DIR", r"D:\Users\wdjty\Downloads\阿武隈幻桃記【製品版ver.1.1】_한글본"))
    if not (game / "data" / "System.json").exists():
        pytest.skip("game folder missing")
    p = Project.create(tmp_path_factory.mktemp("m") / "g", game)
    p.import_game("img/pictures")
    rels = [r for r in p.select(["img/pictures/EV0[1-5]_*/*"]) if min(p.manifest["files"][r]["size"]) >= 400][:60]
    imgs = []
    for r in rels:
        im = Image.open(p.source_path(r)).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        imgs.append((r, np.array(Image.alpha_composite(bg, im).convert("RGB"))))
    return imgs


@pytest.mark.parametrize("p,ox,oy", [(8, 3, 5), (12, 7, 2), (16, 0, 9), (24, 11, 4)])
def test_detect_synthetic(images, p, ox, oy):
    scores, sig_ok = [], 0
    n = 0
    for rel, img in images[:8]:
        h, w = img.shape[:2]
        nby, nbx = max(4, (h // 3) // p), max(4, (w // 3) // p)
        by0, bx0 = (h // 3) // p, (w // 3) // p
        out, gt = synth_mosaic(img, p, ox, oy, (by0, bx0, by0 + nby, bx0 + nbx))
        # 사용자가 넉넉하게 칠한 수동 마스크 (GT 를 p 픽셀 확장)
        manual = mk.expand_mask(gt, p) > 0.5
        try:
            sig = mk.estimate_signature(out, manual)
        except mk.MosaicNotFound:
            continue
        n += 1
        sig_ok += sig["p"] == p
        det, _ = mk.detect_mosaic(out, sig)
        scores.append(iou(det, gt))
    assert n >= 5, "시그니처 추정이 너무 자주 실패"
    assert sig_ok / n >= 0.8, f"p 추정 정확도 {sig_ok}/{n}"
    assert np.median(scores) >= 0.8, f"IoU 중앙값 {np.median(scores):.2f} {np.round(scores, 2)}"


def test_no_false_positive_on_clean_images(images):
    """모자이크를 입히지 않은 이미지에서 탐지 면적이 작아야 한다 (원본 CG 에 모자이크가 있으면 제외)."""
    big = 0
    for rel, img in images[:15]:
        det, _ = mk.detect_mosaic(img, {"p": 12, "tol": 3.0})
        if det.mean() > 0.02:
            big += 1
    assert big <= 3, f"오탐 이미지 {big}/15"


def test_expand_mask():
    m = np.zeros((50, 50), bool); m[20:30, 20:30] = True
    e = mk.expand_mask(m, 3, 2)
    assert e[25, 25] > 0.99 and e[0, 0] == 0 and e[18, 25] > 0.3
