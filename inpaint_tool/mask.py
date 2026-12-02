"""블록 모자이크 탐지 / 시그니처 추정 / 마스크 전파.

원리: 모자이크 영역에서는 블록 내부의 인접 픽셀 차이가 거의 0이고, 차이는 블록 경계
(주기 p, 오프셋 o)에서만 나타난다. 자연스러운 그림은 경계/내부의 기울기 분포가 비슷하다.
  ratio = (경계 열 평균 기울기) / (내부 열 평균 기울기 + eps)
가 x, y 방향 모두 크면 그 윈도우는 "p 블록 모자이크" 후보다.
"""
from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np
from scipy import ndimage as ndi

BOUNDARY_MIN = 2.0   # 경계 열 평균 기울기(채널 합)의 최소값
SHARE_MIN = 0.92     # 경계 열에 몰린 기울기 에너지 비율의 최소값
ACTIVE_MIN = 0.5     # 열 평균 기울기가 이 값을 넘으면 '활성' 경계
ACTIVE_COUNT = 2     # 활성 경계 열 최소 개수
MAX_P = 64


class MosaicNotFound(Exception):
    pass


# ----------------------------------------------------------------------------
# 윈도우 스캔
# ----------------------------------------------------------------------------
def _grads(img: np.ndarray):
    g = img.astype(np.int16)
    gx = np.abs(np.diff(g, axis=1)).sum(2).astype(np.float32)  # (H, W-1)
    gy = np.abs(np.diff(g, axis=0)).sum(2).astype(np.float32)  # (H-1, W)
    return gx, gy


def _boundary_matrix(p: int, n: int) -> np.ndarray:
    """(p, n) bool: 오프셋 o 에서 로컬 기울기 인덱스 i 가 블록 경계인가 ((i+1)%p==o)."""
    idx = (np.arange(n) + 1) % p
    return idx[None, :] == np.arange(p)[:, None]


def _best_offset(profile: np.ndarray, p: int):
    """1D 열/행 평균 기울기 프로파일에서 (best_offset, boundary_share, mean_boundary, active_boundaries).

    boundary_share = 전체 기울기 에너지 중 블록 경계 열에 있는 비율. 진짜 p 블록 모자이크는 ~1,
    p 의 배수(2p, 3p ...)는 에너지 일부만 포함해 낮아지고, 자연스러운 그림은 ~1/p 이다.
    """
    n = profile.shape[0]
    if n < 2 * p:
        return None
    total = float(profile.sum())
    if total <= 0:
        return None
    m = _boundary_matrix(p, n)
    b = m.astype(np.float32) @ profile
    o = int(np.argmax(b))
    share = float(b[o]) / total
    nb = int(m[o].sum())
    active = int((profile[m[o]] > ACTIVE_MIN).sum())
    return o, share, float(b[o]) / max(nb, 1), active


def scan_windows(img: np.ndarray, p: int, region: tuple[int, int, int, int] | None = None,
                 grads=None):
    """p 블록 모자이크로 보이는 윈도우 목록을 돌려준다.

    반환: [(y0, x0, y1, x1, ox, oy, weight)]  (ox, oy 는 전역 좌표 기준 경계 오프셋)
    """
    h, w = img.shape[:2]
    gx, gy = grads if grads is not None else _grads(img)
    win = max(4 * p, 32)
    stride = max(win // 2, 1)
    ry0, rx0, ry1, rx1 = region if region else (0, 0, h, w)
    out = []
    ys = list(range(ry0, max(ry1 - win, ry0) + 1, stride))
    xs = list(range(rx0, max(rx1 - win, rx0) + 1, stride))
    for y0 in ys:
        y1 = min(y0 + win, h)
        for x0 in xs:
            x1 = min(x0 + win, w)
            if y1 - y0 < 2 * p + 2 or x1 - x0 < 2 * p + 2:
                continue
            bx = _best_offset(gx[y0:y1, x0:x1 - 1].mean(0), p)
            by = _best_offset(gy[y0:y1 - 1, x0:x1].mean(1), p)
            if bx is None or by is None:
                continue
            (ox, sx, mbx, ax), (oy, sy, mby, ay) = bx, by
            if (min(sx, sy) >= SHARE_MIN and min(mbx, mby) >= BOUNDARY_MIN
                    and min(ax, ay) >= ACTIVE_COUNT):
                out.append((y0, x0, y1, x1, (x0 + ox) % p, (y0 + oy) % p, float(min(ax, ay))))
    return out


# ----------------------------------------------------------------------------
# 블록 통계
# ----------------------------------------------------------------------------
def _block_index(n: int, p: int, o: int):
    idx = (np.arange(n) - o) // p
    return idx - idx.min()


def _block_stats(img: np.ndarray, p: int, ox: int, oy: int):
    h, w = img.shape[:2]
    bx, by = _block_index(w, p, ox), _block_index(h, p, oy)
    nbx, nby = int(bx.max()) + 1, int(by.max()) + 1
    label = (by[:, None] * nbx + bx[None, :]).ravel()
    n = nbx * nby
    cnt = np.bincount(label, minlength=n).astype(np.float64)
    mean = np.zeros((n, 3))
    std = np.zeros((n, 3))
    for c in range(3):
        ch = img[:, :, c].ravel().astype(np.float64)
        s = np.bincount(label, weights=ch, minlength=n)
        s2 = np.bincount(label, weights=ch * ch, minlength=n)
        m = s / np.maximum(cnt, 1)
        mean[:, c] = m
        std[:, c] = np.sqrt(np.maximum(s2 / np.maximum(cnt, 1) - m * m, 0))
    return (mean.reshape(nby, nbx, 3), std.reshape(nby, nbx, 3), cnt.reshape(nby, nbx), bx, by, nbx, nby)


# ----------------------------------------------------------------------------
# 시그니처 추정 (수동 마스크에서)
# ----------------------------------------------------------------------------
def estimate_signature(img: np.ndarray, mask: np.ndarray, max_p: int = MAX_P) -> dict:
    """수동으로 칠한 마스크 영역에서 블록 크기 p 와 평탄도 허용치를 추정한다.

    마스크가 모자이크보다 넉넉하게 칠해져도 되도록, 마스크 내부의 '모자이크로 보이는 윈도우' 수로 판단한다.
    같은 구조를 만족하는 p 의 약수들도 통과하므로, 통과하는 p 중 가장 큰 값을 고른다.
    """
    mask = mask.astype(bool)
    if not mask.any():
        raise MosaicNotFound("마스크가 비어 있습니다")
    ys, xs = np.where(mask)
    region = (int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1)
    h, w = img.shape[:2]
    best: dict[int, list] = {}
    grads = _grads(img)
    for p in range(2, max_p + 1):
        win = max(4 * p, 32)
        if min(region[2] - region[0], region[3] - region[1]) < win:
            # 마스크가 윈도우보다 작으면 마스크를 윈도우 크기까지 주변으로 확장해 스캔한다.
            cy, cx = (region[0] + region[2]) // 2, (region[1] + region[3]) // 2
            reg = (max(0, cy - win // 2), max(0, cx - win // 2),
                   min(h, cy + win // 2 + 1), min(w, cx + win // 2 + 1))
        else:
            reg = region
        wins = [t for t in scan_windows(img, p, reg, grads)
                if mask[(t[0] + t[2]) // 2, (t[1] + t[3]) // 2]]
        if wins:
            best[p] = wins
    if not best:
        raise MosaicNotFound("마스크 영역에서 블록 모자이크 구조를 찾지 못했습니다")
    area = max(int(mask.sum()), 1)

    def cover_ratio(pp: int) -> float:  # 통과 윈도우가 마스크 면적에서 차지하는 비율 (p 마다 윈도우 크기가 다르므로 정규화)
        stride = max(max(4 * pp, 32) // 2, 1)
        return len(best[pp]) * stride * stride / area

    ok = [pp for pp in best if len(best[pp]) >= 2 and cover_ratio(pp) >= 0.25]
    if not ok:
        raise MosaicNotFound("마스크 영역에서 블록 모자이크 구조를 충분히 찾지 못했습니다")
    p = max(ok)
    wins = best[p]
    # 평탄도 허용치: 투표가 가장 많은 격자로 블록 표준편차 분포를 본다.
    votes: dict = defaultdict(float)
    for t in wins:
        votes[(t[4], t[5])] += t[6]
    ox, oy = max(votes, key=votes.get)
    mean, std, cnt, bx, by, _, _ = _block_stats(img, p, ox, oy)
    inside = np.zeros_like(cnt, dtype=bool)
    inside[by[:, None], bx[None, :]] |= mask  # 블록이 마스크 픽셀을 하나라도 포함하면 True
    full = (cnt >= p * p * 0.9) & inside
    s = std.max(2)[full]
    tol = 3.0 if s.size == 0 else float(np.clip(np.percentile(s[s < 12], 90) * 1.5 + 1.0 if (s < 12).any() else 3.0, 2.0, 8.0))
    return {"p": int(p), "tol": round(tol, 2), "windows": len(wins)}


# ----------------------------------------------------------------------------
# 탐지
# ----------------------------------------------------------------------------
def detect_mosaic(img: np.ndarray, signature: dict, min_blocks: int = 6, diff_min: float = 6.0):
    """시그니처의 블록 크기로 모자이크 영역을 찾아 (bool 마스크, info) 를 돌려준다."""
    p, tol = int(signature["p"]), float(signature.get("tol", 3.0))
    h, w = img.shape[:2]
    wins = scan_windows(img, p)
    info = {"windows": len(wins), "grids": []}
    out = np.zeros((h, w), bool)
    if not wins:
        return out, info
    votes: dict = defaultdict(float)
    for t in wins:
        votes[(t[4], t[5])] += t[6]
    vmax = max(votes.values())
    grids = sorted((g for g, v in votes.items() if v >= 0.25 * vmax), key=lambda g: -votes[g])[:3]
    for ox, oy in grids:
        cover = np.zeros((h, w), bool)
        for t in wins:
            if (t[4], t[5]) == (ox, oy):
                cover[t[0]:t[2], t[1]:t[3]] = True
        grow = max(4 * p, 32) // 2  # 가장자리 윈도우는 일부만 걸쳐 실패하므로 커버리지를 넓힌다
        cover = ndi.binary_dilation(cover, structure=np.ones((3, 3)), iterations=1) if grow <= 1 else             cv2.dilate(cover.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)).astype(bool)
        mean, std, cnt, bx, by, nbx, nby = _block_stats(img, p, ox, oy)
        flat = std.max(2) <= tol
        cov_cnt = np.bincount((by[:, None] * nbx + bx[None, :]).ravel(),
                              weights=cover.ravel().astype(np.float64),
                              minlength=nbx * nby).reshape(nby, nbx)
        in_cover = cov_cnt >= 0.5 * np.maximum(cnt, 1)
        has_diff = np.zeros_like(flat)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb_mean = np.roll(mean, (dy, dx), axis=(0, 1))
            nb_flat = np.roll(flat, (dy, dx), axis=(0, 1))
            d = np.abs(mean - nb_mean).max(2) >= diff_min
            valid = np.ones_like(flat)
            if dy == 1: valid[0, :] = False
            if dy == -1: valid[-1, :] = False
            if dx == 1: valid[:, 0] = False
            if dx == -1: valid[:, -1] = False
            has_diff |= nb_flat & d & valid
        cand = flat & has_diff & in_cover & (cnt >= p * p * 0.5)
        cand = ndi.binary_closing(cand, structure=np.ones((3, 3)), iterations=1)
        cand = ndi.binary_fill_holes(cand)
        lab, n = ndi.label(cand)
        if n:
            sizes = ndi.sum(cand, lab, range(1, n + 1))
            keep = np.isin(lab, [i + 1 for i, s in enumerate(sizes) if s >= min_blocks])
        else:
            keep = cand
        out |= keep[by[:, None], bx[None, :]]
        info["grids"].append({"ox": ox, "oy": oy, "blocks": int(keep.sum())})
    return out, info


# ----------------------------------------------------------------------------
# 전파 (같은 CG 차분)
# ----------------------------------------------------------------------------
def propagate_mask(src_img: np.ndarray, src_mask: np.ndarray, dst_img: np.ndarray,
                   min_inliers: int = 25):
    """src 의 마스크를 특징점 정합으로 dst 좌표계로 옮긴다. 정합 실패 시 None."""
    a = cv2.cvtColor(src_img, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(dst_img, cv2.COLOR_RGB2GRAY)
    orb = cv2.ORB_create(3000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < min_inliers or len(kb) < min_inliers:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(matches) < min_inliers:
        return None
    pa = np.float32([ka[m.queryIdx].pt for m in matches])
    pb = np.float32([kb[m.trainIdx].pt for m in matches])
    mat, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if mat is None or int(inl.sum()) < min_inliers:
        return None
    scale = float(np.hypot(mat[0, 0], mat[1, 0]))
    if not 0.8 <= scale <= 1.25:
        return None
    warped = cv2.warpAffine(src_mask.astype(np.uint8), mat, (dst_img.shape[1], dst_img.shape[0]),
                            flags=cv2.INTER_NEAREST)
    return warped.astype(bool)


def propose_mask(img: np.ndarray, signature: dict, prior_img: np.ndarray | None = None,
                 prior_mask: np.ndarray | None = None) -> dict:
    """반자동 제안: 블록 탐지를 우선하고, 비면 이전 이미지의 마스크 전파를 시도한다."""
    mask, info = detect_mosaic(img, signature)
    if mask.any():
        return {"mask": mask, "source": "detected", "info": info}
    if prior_img is not None and prior_mask is not None:
        warped = propagate_mask(prior_img, prior_mask, img)
        if warped is not None and warped.any():
            return {"mask": warped, "source": "propagated", "info": info}
    return {"mask": mask, "source": "none", "info": info}


# ----------------------------------------------------------------------------
# 마스크 후처리
# ----------------------------------------------------------------------------
def expand_mask(mask: np.ndarray, grow_px: int, feather_px: int = 0) -> np.ndarray:
    """마스크를 grow_px 만큼 확장하고 feather_px 로 가장자리를 부드럽게 한 float32(0~1) 마스크."""
    m = mask.astype(np.uint8) * 255
    if grow_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1))
        m = cv2.dilate(m, k)
    f = m.astype(np.float32) / 255.0
    if feather_px > 0:
        f = cv2.GaussianBlur(f, (0, 0), feather_px)
    return np.clip(f, 0.0, 1.0)
