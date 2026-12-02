"""CLI:  python -m inpaint_tool <명령>

  check [train|inpaint]            외부 도구 점검 (없으면 설치 가이드 출력 후 종료)
  comfyui start|stop|status|serve  자동 구성한 ComfyUI 서버 관리 (start=백그라운드, serve=이 창에서 실행)
  setup [comfyui|kohya|all]        uv 로 ComfyUI(Py3.13)/kohya(Py3.11)를 runtime/ 에 자동 구성 (--yes, --dry-run)
  init <프로젝트폴더> <게임폴더> [--token T]
  import <프로젝트폴더> [--subdir img/pictures]
  dataset <프로젝트폴더> --train "패턴" ...
  tag|train <프로젝트폴더>         WD14 태깅 / LoRA 학습 (kohya 필요)
  export <프로젝트폴더>            확정 결과 재암호화 -> output/
  apply|restore <프로젝트폴더>     게임 폴더에 반영(자동 백업) / 백업에서 복원
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import dataset as ds
from . import comfy_proc, deps, setup_env, train
from .project import Project
from .settings import load_tools


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # 콘솔 코드페이지(cp949 등)에서도 한글 출력이 깨지지 않게
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="inpaint_tool", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("feature", nargs="?", choices=["train", "inpaint"])
    su = sub.add_parser("setup"); su.add_argument("what", nargs="?", default="all", choices=["comfyui", "kohya", "all"])
    su.add_argument("--yes", action="store_true", help="확인 질문 없이 진행"); su.add_argument("--dry-run", action="store_true")
    co = sub.add_parser("comfyui"); co.add_argument("action", choices=["start", "stop", "status", "serve"])
    i = sub.add_parser("init"); i.add_argument("project"); i.add_argument("game"); i.add_argument("--token", default="game_style")
    m = sub.add_parser("import"); m.add_argument("project"); m.add_argument("--subdir", default=None)
    d = sub.add_parser("dataset"); d.add_argument("project"); d.add_argument("--train", nargs="+")
    d.add_argument("--repeats", type=int, default=10)
    for name in ("tag", "train", "export", "apply", "restore"):
        sub.add_parser(name).add_argument("project")
    a = ap.parse_args(argv)

    if a.cmd == "check":
        for feat in ([a.feature] if a.feature else ["train", "inpaint"]):
            checks = deps.check_feature(feat)
            for k in checks:
                print(f"[{feat}] {'OK' if k.ok else 'NG'} {k.name}: {k.detail}")
        bad = [k for f in ([a.feature] if a.feature else ["train", "inpaint"]) for k in deps.check_feature(f) if not k.ok]
        if bad:
            print("\n" + deps.format_failures(bad))
        return 2 if bad else 0
    if a.cmd == "comfyui":
        cfg = load_tools()
        if a.action == "status":
            print(comfy_proc.status(cfg))
        elif a.action == "stop":
            print(comfy_proc.stop_by_pidfile())
        elif a.action == "start":
            print(comfy_proc.start(cfg, detached=True))
            print(f"로그: {comfy_proc.log_path()}  / 종료: python -m inpaint_tool comfyui stop")
        else:  # serve: 이 창에서 실행하고 Ctrl+C 로 종료
            if not comfy_proc.is_managed(cfg):
                print("자동 구성된 ComfyUI 가 없습니다. 먼저: python -m inpaint_tool setup comfyui", file=sys.stderr)
                return 2
            import subprocess
            print("ComfyUI 실행 중... (종료: Ctrl+C)", cfg["comfyui_url"])
            try:
                return subprocess.call(comfy_proc.command(cfg), cwd=cfg["comfyui_dir"])
            except KeyboardInterrupt:
                return 0
        return 0
    if a.cmd == "setup":
        comps = list(setup_env.COMPONENTS) if a.what == "all" else [a.what]
        plan = setup_env.build_plan(comps)
        print("실행 계획:")
        for n, st in enumerate(plan, 1):
            print(f"  {n}. {st.title}")
        print()
        print(f"설치 위치: {setup_env.RUNTIME}  (기존 ComfyUI/kohya_ss, 시스템 Python 은 변경하지 않음)")
        print("다운로드 용량: 약 10~15GB (PyTorch CUDA 빌드 포함), 시간: 20~40분")
        if a.dry_run:
            return 0
        if not a.yes and input("진행하시겠습니까? (y/N) ").strip().lower() != "y":
            print("취소했습니다.")
            return 1
        try:
            for line in setup_env.run_setup(comps):
                print(line)
        except setup_env.SetupError as e:
            print(f"[설치 실패] {e}", file=sys.stderr)
            return 2
        return 0
    if a.cmd == "init":
        p = Project.create(Path(a.project), Path(a.game), trigger_token=a.token)
        print(f"프로젝트 생성: {p.root}  (content_root={p.content_root})")
        return 0

    p = Project.load(Path(a.project))
    if a.cmd == "import":
        r = p.import_game(a.subdir)
        print(f"복호화 {r['imported']}개, 건너뜀 {len(r['skipped'])}개")
        for rel, why in r["skipped"][:10]:
            print("  skip:", rel, why)
    elif a.cmd == "dataset":
        if a.train:
            p.config["train_include"] = a.train
            p.save()
        rep = ds.build_dataset(p, repeats_base=a.repeats)
        print(f"이미지 {rep['images']}장, 그룹 {rep['groups']}개, 반복 포함 {rep['total_repeated']}회/에폭")
    elif a.cmd in ("tag", "train"):
        deps.require_or_exit("train")
        cmd = train.build_wd14_command(p) if a.cmd == "tag" else train.build_train_command(p)
        for line in train.run_streaming(cmd, cwd=load_tools()["kohya_dir"]):
            print(line)
    elif a.cmd == "export":
        r = p.export()
        print(f"재암호화 {len(r['written'])}개 -> {p.output_dir}")
        for rel, why in r["rejected"]:
            print("  거부:", rel, why)
        return 1 if r["rejected"] else 0
    elif a.cmd == "apply":
        print(f"{len(p.apply_to_game()['applied'])}개 반영 (원본 백업: {p.backup_dir})")
    elif a.cmd == "restore":
        print(f"{len(p.restore_from_backup()['restored'])}개 복원")
    return 0


if __name__ == "__main__":
    sys.exit(main())
