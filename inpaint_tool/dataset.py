"""학습 데이터셋 빌더 (kohya 형식).

- 알파가 있으면 중립 회색에 합성하고 불투명 영역 bbox 로 자른다 (투명부가 검게 학습되는 것을 방지).
- 같은 몸/다른 표정 차분은 perceptual hash 로 묶어 그룹당 반복 횟수를 줄인다 (과적합 방지).
- 출력: dataset/<반복수>_<trigger>/NNNN.png + NNNN.txt (캡션 = trigger_token [+ 추가 태그])
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .project import Project

GRAY = (128, 128, 128)
ALPHA_THRESHOLD = 8
MIN_SIDE = 256  # 알파 크롭 후 짧은 변이 이보다 작으면 눈물/홍조 같은 '부품 레이어'로 보고 제외한다 (kohya 버킷 계산도 깨짐)


def load_flat_rgb(path: Path, bg=GRAY, crop_alpha: bool = True) -> Image.Image:
    """RGBA 를 단색 배경에 합성한 RGB 로 돌려준다. crop_alpha 면 불투명 bbox 로 자른다."""
    im = Image.open(path)
    im.load()
    if im.mode in ("RGBA", "LA") or "transparency" in im.info:
        rgba = im.convert("RGBA")
        if crop_alpha:
            a = np.array(rgba.getchannel("A"))
            ys, xs = np.where(a > ALPHA_THRESHOLD)
            if ys.size:
                rgba = rgba.crop((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        base = Image.new("RGBA", rgba.size, bg + (255,))
        return Image.alpha_composite(base, rgba).convert("RGB")
    return im.convert("RGB")


def dhash(im: Image.Image, size: int = 8) -> int:
    g = im.convert("L").resize((size + 1, size), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def group_by_hash(hashes: list[int], threshold: int) -> list[int]:
    """해밍 거리 <= threshold 인 이미지끼리 같은 그룹 (union-find). 그룹 번호 목록을 돌려준다."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if hamming(hashes[i], hashes[j]) <= threshold:
                parent[find(i)] = find(j)
    roots: dict[int, int] = {}
    return [roots.setdefault(find(i), len(roots)) for i in range(len(hashes))]


def repeats_for_group(size: int, base: int) -> int:
    """그룹 크기 g 에 대해 base/sqrt(g) 회 반복 (전체 노출은 줄이되 표정 다양성은 유지)."""
    return max(1, round(base / math.sqrt(size)))


def build_dataset(project: Project, rels: list[str] | None = None, repeats_base: int = 10,
                  group_threshold: int = 10, group_diffs: bool = True, max_side: int = 2048,
                  min_side: int = MIN_SIDE, extra_tags: str = "") -> dict:
    rels = rels if rels is not None else project.train_files()
    if not rels:
        raise ValueError("학습용 CG 가 선택되지 않았습니다 (train_include 패턴 확인)")
    token = project.config["trigger_token"]
    out_root = project.dataset_dir
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)

    images, kept, skipped = [], [], []
    for rel in rels:
        im = load_flat_rgb(project.source_path(rel))
        if min(im.size) < min_side:
            skipped.append({"rel": rel, "size": list(im.size), "reason": f"짧은 변 {min(im.size)}px < {min_side}px (부품 레이어)"})
            continue
        if max(im.size) > max_side:
            s = max_side / max(im.size)
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        images.append(im)
        kept.append(rel)
    rels = kept
    if not images:
        raise ValueError(f"사용할 수 있는 학습 이미지가 없습니다 (제외 {len(skipped)}장, 짧은 변 {min_side}px 미만)")

    if group_diffs:
        groups = group_by_hash([dhash(im) for im in images], group_threshold)
    else:
        groups = list(range(len(images)))
    sizes = {g: groups.count(g) for g in set(groups)}

    caption = token + (", " + extra_tags if extra_tags else "")
    report = {"images": len(images), "groups": len(sizes), "skipped": skipped, "files": []}
    for i, (rel, im, g) in enumerate(zip(rels, images, groups)):
        rep = repeats_for_group(sizes[g], repeats_base)
        d = out_root / f"{rep}_{token}"
        d.mkdir(exist_ok=True)
        stem = f"{i:04d}"
        im.save(d / f"{stem}.png")
        (d / f"{stem}.txt").write_text(caption, encoding="utf-8")
        report["files"].append({"rel": rel, "group": g, "repeats": rep, "size": list(im.size)})
    report["total_repeated"] = sum(f["repeats"] for f in report["files"])
    (out_root / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return report
