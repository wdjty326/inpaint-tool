"""RPG Maker MV/MZ 이미지 암복호화.

형식: [16바이트 가짜 헤더(RPGMV...)] + [본문 (첫 16바이트만 키와 XOR)]
- 파일 판별은 확장자(.png_ / .rpgmvp 등)가 아니라 헤더 시그니처로 한다.
- 재암호화는 원본 헤더를 그대로 재사용해 바이트 단위로 원본과 동일하게 복원한다.
"""
from __future__ import annotations

import json
from pathlib import Path

HEADER_LEN = 16
SIGNATURE = b"RPGMV"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
KEY_LEN = 16


class CryptoError(Exception):
    pass


def is_encrypted(head: bytes) -> bool:
    """파일 앞부분(최소 16바이트)이 RPG Maker 암호화 헤더인지."""
    return len(head) >= HEADER_LEN and head[: len(SIGNATURE)] == SIGNATURE


def find_content_root(path: Path) -> Path:
    """System.json 을 포함한 data 폴더의 부모(= img 폴더가 있는 게임 콘텐츠 루트)를 찾는다.

    게임 폴더, www 폴더, 그 하위(img 등) 어느 것을 줘도 동작한다.
    """
    path = Path(path).resolve()
    candidates = [path, path / "www"]
    candidates += list(path.parents)[:3]
    for c in candidates:
        if (c / "data" / "System.json").is_file():
            return c
    raise CryptoError(f"System.json 을 찾을 수 없습니다: {path}")


def load_key(content_root: Path) -> bytes:
    data = json.loads((Path(content_root) / "data" / "System.json").read_text(encoding="utf-8"))
    key_hex = data.get("encryptionKey")
    if not key_hex:
        raise CryptoError("System.json 에 encryptionKey 가 없습니다 (암호화되지 않은 게임일 수 있음)")
    key = bytes.fromhex(key_hex)
    if len(key) != KEY_LEN:
        raise CryptoError(f"encryptionKey 길이가 비정상입니다: {len(key)}바이트")
    return key


def _xor_head(body: bytearray, key: bytes) -> None:
    for i in range(min(len(key), len(body))):
        body[i] ^= key[i]


def split_header(data: bytes) -> tuple[bytes, bytes]:
    if not is_encrypted(data):
        raise CryptoError("RPG Maker 암호화 헤더가 아닙니다")
    return data[:HEADER_LEN], data[HEADER_LEN:]


def decrypt(data: bytes, key: bytes) -> bytes:
    """암호화 파일 바이트 -> PNG 바이트. PNG 시그니처 검증 실패 시 CryptoError."""
    _, body = split_header(data)
    body = bytearray(body)
    _xor_head(body, key)
    if bytes(body[: len(PNG_SIGNATURE)]) != PNG_SIGNATURE:
        raise CryptoError("복호화 결과가 PNG가 아닙니다 (키 불일치 또는 커스텀 암호화)")
    return bytes(body)


def encrypt(png: bytes, key: bytes, header: bytes) -> bytes:
    """PNG 바이트 -> 암호화 파일 바이트. header 는 원본에서 보관한 16바이트."""
    if len(header) != HEADER_LEN or not is_encrypted(header):
        raise CryptoError("유효하지 않은 헤더입니다")
    if png[: len(PNG_SIGNATURE)] != PNG_SIGNATURE:
        raise CryptoError("PNG 데이터가 아닙니다")
    body = bytearray(png)
    _xor_head(body, key)
    return header + bytes(body)
