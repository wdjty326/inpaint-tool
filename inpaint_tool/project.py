"""프로젝트(게임 1개) 관리: 입수(복호화) / 선택 / 재암호화 출력.

projects/<이름>/
  project.json   설정 (게임 경로, 선택, trigger_token ...)
  manifest.json  복호화한 파일별 원본 정보 (상대경로, 헤더, 해시, 크기, 알파)
  source/        복호화된 PNG (원본 상대경로 유지, 확장자 .png)
  results/       확정한 인페인팅 결과 PNG (source 와 같은 상대경로)
  output/        재암호화 결과 (게임 폴더와 같은 상대경로/원본 확장자)
"""
from __future__ import annotations

import fnmatch
import hashlib
import io
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from . import rpgm_crypto as rc

DEFAULT_CONFIG = {
    "game_dir": "",
    "scan_subdir": "img",          # content_root 기준, 입수할 하위 폴더
    "trigger_token": "game_style",
    "train_include": [],           # 학습용 CG 패턴 (content_root 기준 상대경로, fnmatch)
    "train_exclude": [],
    "target_include": [],          # 복원 대상 CG 패턴
    "target_exclude": [],
    "lora": "",                    # ComfyUI 에서 쓸 LoRA 파일명
    "mosaic_signature": None,
}


@dataclass
class Project:
    root: Path
    config: dict = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)

    # ---- 경로 ----
    @property
    def source_dir(self) -> Path: return self.root / "source"
    @property
    def results_dir(self) -> Path: return self.root / "results"
    @property
    def output_dir(self) -> Path: return self.root / "output"
    @property
    def masks_dir(self) -> Path: return self.root / "masks"
    @property
    def dataset_dir(self) -> Path: return self.root / "dataset"
    @property
    def loras_dir(self) -> Path: return self.root / "loras"
    @property
    def backup_dir(self) -> Path: return self.root / "backup"

    # ---- 생성/로드/저장 ----
    @classmethod
    def create(cls, root: Path, game_dir: Path, **overrides) -> "Project":
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        cfg = dict(DEFAULT_CONFIG, game_dir=str(Path(game_dir).resolve()), **overrides)
        p = cls(root=root, config=cfg)
        p.save()
        return p

    @classmethod
    def load(cls, root: Path) -> "Project":
        root = Path(root)
        cfg = dict(DEFAULT_CONFIG, **json.loads((root / "project.json").read_text(encoding="utf-8")))
        mpath = root / "manifest.json"
        manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else {}
        return cls(root=root, config=cfg, manifest=manifest)

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "project.json").write_text(
            json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.manifest:
            (self.root / "manifest.json").write_text(
                json.dumps(self.manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 게임 ----
    @property
    def content_root(self) -> Path:
        return rc.find_content_root(Path(self.config["game_dir"]))

    # ---- 입수 ----
    def import_game(self, subdir: str | None = None, progress=None) -> dict:
        """게임의 암호화 이미지를 헤더 기준으로 찾아 source/ 로 복호화한다.

        subdir: content_root 기준 하위 폴더 (기본: config.scan_subdir, 예: 'img/pictures')
        반환: {'imported': n, 'skipped': [(rel, reason)], 'key_hex': ...}
        """
        root = self.content_root
        key = rc.load_key(root)
        scan = root / (subdir or self.config["scan_subdir"])
        if not scan.is_dir():
            raise rc.CryptoError(f"스캔 폴더가 없습니다: {scan}")
        files = sorted(p for p in scan.rglob("*") if p.is_file())
        files_meta = self.manifest.setdefault("files", {})
        self.manifest["key_hex"] = key.hex()
        skipped, imported = [], 0
        for i, f in enumerate(files):
            if progress:
                progress(i / max(1, len(files)), f.name)
            rel = f.relative_to(root).as_posix()
            with open(f, "rb") as fh:
                head = fh.read(rc.HEADER_LEN)
            if not rc.is_encrypted(head):
                continue
            data = f.read_bytes()
            try:
                png = rc.decrypt(data, key)
                im = Image.open(io.BytesIO(png))
                im.load()
            except Exception as e:  # 커스텀 암호화 등: 추측 처리하지 않고 보고
                skipped.append((rel, f"{type(e).__name__}: {e}"))
                continue
            dst = self.source_dir / Path(rel).with_suffix(".png")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(png)
            has_alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
            files_meta[rel] = {
                "header": data[: rc.HEADER_LEN].hex(),
                "sha256": hashlib.sha256(data).hexdigest(),
                "ext": f.suffix,
                "size": [im.width, im.height],
                "mode": im.mode,
                "alpha": bool(has_alpha),
            }
            imported += 1
        self.save()
        return {"imported": imported, "skipped": skipped, "key_hex": key.hex()}

    # ---- 선택 ----
    def source_path(self, rel: str) -> Path:
        return self.source_dir / Path(rel).with_suffix(".png")

    def result_path(self, rel: str) -> Path:
        return self.results_dir / Path(rel).with_suffix(".png")

    def select(self, include: list[str], exclude: list[str] | None = None) -> list[str]:
        """manifest 의 상대경로 중 include 패턴(fnmatch)에 맞고 exclude 에 안 맞는 것."""
        exclude = exclude or []
        out = []
        for rel in sorted(self.manifest.get("files", {})):
            if any(fnmatch.fnmatch(rel, pat) for pat in include) and not any(
                    fnmatch.fnmatch(rel, pat) for pat in exclude):
                out.append(rel)
        return out

    def train_files(self) -> list[str]:
        return self.select(self.config["train_include"], self.config["train_exclude"])

    def target_files(self) -> list[str]:
        return self.select(self.config["target_include"], self.config["target_exclude"])

    # ---- 재암호화 출력 ----
    def export(self, rels: list[str] | None = None) -> dict:
        """results/ 의 확정 결과를 원래 키/헤더로 재암호화해 output/ 에 쓴다.

        출력 전 검증: 키 일치, 해상도 동일, 복호화 후 PNG 로 열림. 실패한 파일은 출력하지 않는다.
        """
        root = self.content_root
        key = rc.load_key(root)
        if self.manifest.get("key_hex") and self.manifest["key_hex"] != key.hex():
            raise rc.CryptoError("System.json 의 키가 입수 당시와 다릅니다. 중단합니다.")
        meta = self.manifest.get("files", {})
        if rels is None:
            rels = [r for r in sorted(meta) if self.result_path(r).exists()]
        written, rejected = [], []
        for rel in rels:
            m = meta.get(rel)
            res = self.result_path(rel)
            if m is None or not res.exists():
                rejected.append((rel, "manifest 또는 결과 파일 없음"))
                continue
            try:
                im = Image.open(res)
                if list(im.size) != m["size"]:
                    raise ValueError(f"해상도 불일치 {list(im.size)} != {m['size']}")
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                enc = rc.encrypt(buf.getvalue(), key, bytes.fromhex(m["header"]))
                chk = Image.open(io.BytesIO(rc.decrypt(enc, key)))
                chk.load()
                if list(chk.size) != m["size"]:
                    raise ValueError("재검증 해상도 불일치")
            except Exception as e:
                rejected.append((rel, f"{type(e).__name__}: {e}"))
                continue
            dst = self.output_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(enc)
            written.append(rel)
        return {"written": written, "rejected": rejected}

    def apply_to_game(self, rels: list[str] | None = None) -> dict:
        """output/ 의 파일을 게임 폴더에 반영한다. 덮어쓸 원본은 backup/ 에 먼저 복사한다."""
        root = self.content_root
        rels = rels or [p.relative_to(self.output_dir).as_posix()
                        for p in self.output_dir.rglob("*") if p.is_file()]
        applied = []
        for rel in rels:
            src = self.output_dir / rel
            dst = root / rel
            bak = self.backup_dir / rel
            if not src.exists():
                continue
            if dst.exists() and not bak.exists():  # 최초 원본만 보관
                bak.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dst, bak)
            shutil.copy2(src, dst)
            applied.append(rel)
        return {"applied": applied}

    def restore_from_backup(self) -> dict:
        root = self.content_root
        restored = []
        if self.backup_dir.exists():
            for bak in self.backup_dir.rglob("*"):
                if bak.is_file():
                    rel = bak.relative_to(self.backup_dir).as_posix()
                    shutil.copy2(bak, root / rel)
                    restored.append(rel)
        return {"restored": restored}
