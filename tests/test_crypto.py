import hashlib
import os
from pathlib import Path

import pytest

from inpaint_tool import rpgm_crypto as rc

GAME = Path(os.environ.get("GAME_DIR", r"D:\Users\wdjty\Downloads\阿武隈幻桃記【製品版ver.1.1】_한글본"))


def test_roundtrip_synthetic():
    key = bytes(range(16))
    header = bytes.fromhex("5250474d560000000003010000000000")
    png = rc.PNG_SIGNATURE + os.urandom(100)
    enc = rc.encrypt(png, key, header)
    assert rc.is_encrypted(enc[:16])
    assert rc.decrypt(enc, key) == png


def test_wrong_key_rejected():
    key = bytes(range(16))
    header = bytes.fromhex("5250474d560000000003010000000000")
    enc = rc.encrypt(rc.PNG_SIGNATURE + b"x" * 32, key, header)
    with pytest.raises(rc.CryptoError):
        rc.decrypt(enc, bytes(16))


@pytest.mark.skipif(not (GAME / "data" / "System.json").exists(), reason="game folder missing")
def test_roundtrip_game_pictures_byte_identical():
    root = rc.find_content_root(GAME / "img" / "pictures")
    key = rc.load_key(root)
    files = [p for p in (root / "img" / "pictures").rglob("*") if p.is_file()]
    checked = 0
    for p in files:
        data = p.read_bytes()
        if not rc.is_encrypted(data[:16]):
            continue
        header, _ = rc.split_header(data)
        png = rc.decrypt(data, key)
        assert rc.encrypt(png, key, header) == data, p
        checked += 1
    assert checked > 100
