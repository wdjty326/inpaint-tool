"""성인 캐릭터 전용 안전장치.

이 도구는 성인 캐릭터가 등장하는 CG 만 처리한다. 다음 세 곳에서 어린 캐릭터를 뜻하는 용어를 막는다.
  1. 인페인팅 프롬프트(inpaint.inpaint_candidates)      : 포함되면 생성을 거부
  2. 자동 태깅 결과(tagger / Session.auto_tag)          : 포함되면 해당 이미지를 거부
  3. 학습 캡션(train.build_train_command)               : 포함되면 학습을 거부
또한 네거티브 프롬프트에는 항상 미성년 관련 용어를 추가한다 (사용자가 지울 수 없음).

주의: 용어 기반의 보조 장치이며 완전한 판별을 보장하지 않는다. 처리 대상이 성인 캐릭터인지는 사용자가 확인해야 한다.
"""
from __future__ import annotations

import re
from pathlib import Path

MINOR_TERMS = (
    "loli", "lolicon", "shota", "shotacon", "child", "children", "kid", "kids", "toddler", "infant", "baby",
    "underage", "minor", "preteen", "pre teen", "aged down", "young girl", "young boy", "little girl", "little boy",
    "female child", "male child", "elementary school student", "elementary schooler", "schoolchild",
)
NEGATIVE_ALWAYS = "child, loli, shota, toddler, underage, young girl, young boy, aged down"

_PATTERN = re.compile(r"(?<![a-z0-9])(" + "|".join(re.escape(t) for t in sorted(MINOR_TERMS, key=len, reverse=True))
                      + r")(?![a-z0-9])")


class AdultOnlyError(Exception):
    """어린 캐릭터를 뜻하는 용어가 감지되어 처리를 거부할 때."""


def find_minor_terms(text: str) -> list[str]:
    norm = re.sub(r"[_\-]+", " ", text.lower())
    return sorted(set(_PATTERN.findall(norm)))


def assert_adult_text(text: str, what: str) -> None:
    hits = find_minor_terms(text)
    if hits:
        raise AdultOnlyError(f"{what}에 어린 캐릭터를 뜻하는 용어가 있어 처리를 거부합니다: {', '.join(hits)}. "
                             "이 도구는 성인 캐릭터만 처리합니다.")


def compose_negative(user_negative: str) -> str:
    """사용자 네거티브 프롬프트에 미성년 관련 용어를 항상 덧붙인다."""
    base = user_negative.strip().rstrip(",")
    return f"{base}, {NEGATIVE_ALWAYS}" if base else NEGATIVE_ALWAYS


def scan_captions(dataset_dir: Path) -> None:
    """학습 캡션(.txt)에 어린 캐릭터를 뜻하는 용어가 있으면 거부한다."""
    bad = []
    for f in sorted(Path(dataset_dir).glob("*/*.txt")):
        hits = find_minor_terms(f.read_text(encoding="utf-8", errors="replace"))
        if hits:
            bad.append(f"{f.parent.name}/{f.name} ({', '.join(hits)})")
    if bad:
        raise AdultOnlyError(f"학습 캡션 {len(bad)}개에 어린 캐릭터를 뜻하는 용어가 있어 학습을 거부합니다: "
                             + "; ".join(bad[:5]) + ". 해당 이미지를 학습용 CG에서 제외하고 데이터셋을 다시 만드세요.")
