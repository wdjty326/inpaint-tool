"""Gradio UI 진입점:  python app.py"""
from __future__ import annotations

import sys
import traceback

import gradio as gr
import numpy as np

from inpaint_tool import comfy_proc, deps, setup_env, train
from inpaint_tool.session import Session
from inpaint_tool.settings import load_tools, save_tools

S = Session()


def safe(fn):
    """UI 핸들러 예외를 상태 텍스트로 바꿔 보여준다 (앱이 죽지 않게)."""
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            return f"오류: {type(e).__name__}: {e}"
    return wrap


# ---------------------------------------------------------------- 프로젝트/입수
@safe
def ui_open(root, game_dir, token):
    return S.open_project(root, game_dir, token)


def ui_import(subdir, progress=gr.Progress()):
    try:
        return S.import_game(subdir, lambda f, n: progress(f, desc=n))
    except Exception as e:  # noqa: BLE001
        return f"오류: {type(e).__name__}: {e}"


# ---------------------------------------------------------------- 선택
def ui_select(train_text, target_text):
    try:
        msg, tr, tg = S.set_selection(train_text, target_text)
        return msg, S.thumbs(tr), gr.update(choices=tg, value=tg[0] if tg else None), tg
    except Exception as e:  # noqa: BLE001
        return f"오류: {type(e).__name__}: {e}", [], gr.update(), []


# ---------------------------------------------------------------- 학습
@safe
def ui_dataset(repeats, group_diffs, extra_tags):
    return S.build_dataset(repeats, group_diffs, extra_tags)


def _stream(cmd_fn, feature):
    checks = deps.check_feature(feature)
    if not all(c.ok for c in checks):
        yield deps.format_failures(checks)
        return
    log: list[str] = []
    try:
        for line in train.run_streaming(cmd_fn(), cwd=load_tools()["kohya_dir"]):
            log.append(line)
            yield "\n".join(log[-40:])
    except Exception as e:  # noqa: BLE001
        log.append(f"오류: {e}")
        yield "\n".join(log[-40:])
    else:
        yield "\n".join(log[-40:]) + "\n완료"


def ui_tag():
    yield from _stream(lambda: train.build_wd14_command(S.need()), "train")


def ui_train():
    yield from _stream(lambda: train.build_train_command(S.need()), "train")


@safe
def ui_install_lora(filename):
    p = S.need()
    f = p.loras_dir / filename
    return f"ComfyUI 에 설치하고 프로젝트에 등록했습니다: {train.install_lora(p, f)}"


def ui_lora_choices():
    p = S.project
    files = sorted(x.name for x in p.loras_dir.glob("*.safetensors")) if p else []
    return gr.update(choices=files, value=files[-1] if files else None)


# ---------------------------------------------------------------- 마스크
def _editor(rel, mask=None):
    img, saved = S.load_target(rel)
    return S.editor_value(img, mask if mask is not None else saved), img.shape[:2]


def ui_load_target(rel):
    if not rel:
        return None, "대상 CG 를 선택하세요"
    try:
        val, _ = _editor(rel)
        sig = S.need().config.get("mosaic_signature")
        return val, f"로드: {rel} / 시그니처: {sig}"
    except Exception as e:  # noqa: BLE001
        return None, f"오류: {type(e).__name__}: {e}"


def ui_learn(rel, editor):
    try:
        img, _ = S.load_target(rel)
        mask = S.editor_to_mask(editor, img.shape[:2])
        sig = S.learn_signature(rel, mask)
        return f"시그니처 학습 완료: {sig}"
    except Exception as e:  # noqa: BLE001
        return f"오류: {type(e).__name__}: {e}"


def ui_propose(rel):
    try:
        r = S.propose(rel)
        val, _ = _editor(rel, r["mask"])
        return val, f"제안 마스크: {r['source']} (면적 {r['mask'].mean() * 100:.1f}%) - 확인/수정 후 '마스크 확정'"
    except Exception as e:  # noqa: BLE001
        return gr.update(), f"오류: {type(e).__name__}: {e}"


def ui_accept(rel, editor):
    try:
        img, _ = S.load_target(rel)
        return S.accept_mask(rel, S.editor_to_mask(editor, img.shape[:2]))
    except Exception as e:  # noqa: BLE001
        return f"오류: {type(e).__name__}: {e}"


def ui_next(rel, choices):
    """다음 대상으로 이동하고 자동 제안까지 실행한다 (반자동 루프)."""
    if not choices or rel not in choices:
        return gr.update(), None, "대상 목록이 없습니다"
    nxt = choices[(choices.index(rel) + 1) % len(choices)]
    val, msg = ui_propose(nxt)
    return gr.update(value=nxt), val, msg


# ---------------------------------------------------------------- 인페인팅
def ui_generate(rel, editor, pos, denoise, lora_strength, steps, cfg, n, seed):
    try:
        img, _ = S.load_target(rel)
        mask = S.editor_to_mask(editor, img.shape[:2])
        if not mask.any():
            return [], "마스크가 비어 있습니다"
        s = S.settings_from_ui(pos, denoise, lora_strength, steps, cfg, n, seed)
        S.cands = S.generate(rel, mask, s)
        return S.cands, f"후보 {len(S.cands)}장 생성"
    except Exception as e:  # noqa: BLE001
        return [], f"오류: {type(e).__name__}: {e}"


def ui_pick(evt: gr.SelectData):
    return evt.index


def ui_confirm(rel, idx):
    try:
        if idx is None or not S.cands:
            return "후보를 먼저 클릭해 선택하세요"
        return S.confirm(rel, S.cands[int(idx)])
    except Exception as e:  # noqa: BLE001
        return f"오류: {type(e).__name__}: {e}"


# ---------------------------------------------------------------- 내보내기
@safe
def ui_export():
    r = S.need().export()
    msg = f"재암호화 {len(r['written'])}개 출력 -> {S.project.output_dir}"
    if r["rejected"]:
        msg += "\n거부: " + "; ".join(f"{a} ({b})" for a, b in r["rejected"][:5])
    return msg


@safe
def ui_apply(confirm):
    if not confirm:
        return "체크박스로 확인한 뒤 실행하세요 (원본은 backup/ 에 자동 보관됩니다)"
    return f"게임 폴더에 {len(S.need().apply_to_game()['applied'])}개 반영 (원본 백업: {S.project.backup_dir})"


@safe
def ui_restore():
    return f"{len(S.need().restore_from_backup()['restored'])}개 원본 복원"


def ui_deps():
    out = []
    for feat in ("train", "inpaint"):
        for c in deps.check_feature(feat):
            out.append(f"[{feat}] {'OK ' if c.ok else 'NG '} {c.name}: {c.detail}")
    fails = [c for f in ("train", "inpaint") for c in deps.check_feature(f) if not c.ok]
    return "\n".join(out) + ("\n\n" + deps.format_failures(fails) if fails else "")


def ui_save_tools(url, cdir, kdir, kpy, ckpt):
    cfg = load_tools()  # comfyui_python 같은 UI 에 없는 항목은 보존
    cfg.update({"comfyui_url": url, "comfyui_dir": cdir, "kohya_dir": kdir, "kohya_python": kpy,
                "base_checkpoint": ckpt})
    save_tools(cfg)
    return "저장했습니다: tools.json"


def ui_comfy_start():
    try:
        return comfy_proc.start(detached=True)
    except Exception as e:  # noqa: BLE001
        return f"오류: {e}"


def ui_comfy_stop():
    return comfy_proc.stop_by_pidfile()


def ui_comfy_status():
    return comfy_proc.status()


def ui_setup(what, confirmed):
    if not confirmed:
        yield "다운로드 용량(약 10~15GB)과 설치 위치(runtime/)를 확인했다면 체크박스를 켜고 다시 누르세요."
        return
    comps = list(setup_env.COMPONENTS) if what == "all" else [what]
    log: list[str] = []
    try:
        for line in setup_env.run_setup(comps):
            log.append(line)
            yield "\n".join(log[-40:])
    except Exception as e:  # noqa: BLE001
        log.append(f"[설치 실패] {e}")
        yield "\n".join(log[-40:])


def build_ui() -> gr.Blocks:
    t = load_tools()
    with gr.Blocks(title="RPG Maker CG 모자이크 인페인팅") as demo:
        gr.Markdown("# RPG Maker MV/MZ CG 모자이크 인페인팅\n게임 폴더(암호화 이미지) → 복호화 → 학습 → 인페인팅 → **같은 키로 재암호화**")
        with gr.Tab("0. 환경/설정"):
            with gr.Row():
                url = gr.Textbox(t["comfyui_url"], label="ComfyUI URL")
                cdir = gr.Textbox(t["comfyui_dir"], label="ComfyUI 폴더 (models/ 가 있는 곳)")
            with gr.Row():
                kdir = gr.Textbox(t["kohya_dir"], label="kohya sd-scripts 폴더")
                kpy = gr.Textbox(t["kohya_python"], label="kohya python.exe")
                ckpt = gr.Textbox(t["base_checkpoint"], label="SDXL 체크포인트 파일명")
            with gr.Row():
                b_save, b_chk = gr.Button("설정 저장"), gr.Button("설치 여부 점검")
            env_out = gr.Textbox(label="결과/설치 가이드", lines=14)
            gr.Markdown("**자동 구성**: uv 로 이 도구 폴더(`runtime/`)에 ComfyUI(Python 3.13)와 kohya sd-scripts(Python 3.11)를 "
                        "설치합니다. 기존 설치와 시스템 Python 은 건드리지 않습니다. 설치 후 경로 입력칸은 새로고침하면 반영됩니다.")
            with gr.Row():
                what = gr.Radio(["all", "comfyui", "kohya"], value="all", label="구성요소")
                sure = gr.Checkbox(False, label="약 10~15GB 다운로드, 20~40분 소요를 확인했습니다")
                b_setup = gr.Button("환경 자동 구성(설치)")
            b_setup.click(ui_setup, [what, sure], env_out)
            with gr.Row():
                b_cs, b_cx, b_cst = gr.Button("ComfyUI 시작"), gr.Button("ComfyUI 종료"), gr.Button("ComfyUI 상태")
            b_cs.click(ui_comfy_start, None, env_out)
            b_cx.click(ui_comfy_stop, None, env_out)
            b_cst.click(ui_comfy_status, None, env_out)
            b_save.click(ui_save_tools, [url, cdir, kdir, kpy, ckpt], env_out)
            b_chk.click(ui_deps, None, env_out)

        with gr.Tab("1. 프로젝트/입수"):
            root = gr.Textbox("D:/MosaicInpaintTool/projects/mygame", label="프로젝트 폴더")
            game = gr.Textbox("", label="게임 폴더 (Game.exe/data 가 있는 곳, 새 프로젝트일 때)")
            token = gr.Textbox("game_style", label="trigger_token (LoRA 호출 단어)")
            b_open = gr.Button("프로젝트 열기/만들기")
            sub = gr.Textbox("img/pictures", label="입수할 하위 폴더 (게임 루트 기준)")
            b_imp = gr.Button("암호화 이미지 복호화(입수)")
            st1 = gr.Textbox(label="상태", lines=4)
            b_open.click(ui_open, [root, game, token], st1)
            b_imp.click(ui_import, [sub], st1)

        with gr.Tab("2. CG 선택"):
            tr_t = gr.Textbox("img/pictures/01*/*", label="학습용 CG 패턴 (줄바꿈 구분, fnmatch)", lines=3)
            tg_t = gr.Textbox("img/pictures/EV*/*", label="복원 대상 CG 패턴", lines=3)
            b_sel = gr.Button("선택 적용/미리보기")
            st2 = gr.Textbox(label="상태")
            gal = gr.Gallery(label="학습용 CG 미리보기(최대 24)", columns=6, height=360)

        with gr.Tab("3. LoRA 학습"):
            with gr.Row():
                rep = gr.Slider(1, 40, 10, step=1, label="기본 반복 횟수")
                grp = gr.Checkbox(True, label="표정 차분 그룹핑")
                tags = gr.Textbox("", label="캡션 추가 태그 (선택)")
            b_ds = gr.Button("1) 데이터셋 생성")
            b_tag = gr.Button("2) WD14 태깅 (kohya 필요, 선택)")
            b_tr = gr.Button("3) 학습 시작 (kohya 필요)")
            log = gr.Textbox(label="로그", lines=14)
            with gr.Row():
                lsel = gr.Dropdown([], label="학습된 LoRA (프로젝트 loras/)")
                b_ref, b_inst = gr.Button("목록 새로고침"), gr.Button("ComfyUI 에 설치/등록")
            b_ds.click(ui_dataset, [rep, grp, tags], log)
            b_tag.click(ui_tag, None, log)
            b_tr.click(ui_train, None, log)
            b_ref.click(ui_lora_choices, None, lsel)
            b_inst.click(ui_install_lora, [lsel], log)

        with gr.Tab("4. 마스크/인페인팅"):
            tsel = gr.Dropdown([], label="복원 대상 CG")
            tchoices = gr.State([])
            b_load = gr.Button("불러오기")
            editor = gr.ImageEditor(type="numpy", image_mode="RGBA", label="브러시로 모자이크 영역을 칠하세요",
                                    brush=gr.Brush(colors=["#ff0000"], default_color="#ff0000", color_mode="fixed",
                                                   default_size=24),
                                    canvas_size=(1000, 1000), height=640, sources=None,
                                    transforms=[])
            with gr.Row():
                b_learn = gr.Button("수동 마스크로 시그니처 학습 (첫 이미지)")
                b_prop = gr.Button("자동 제안")
                b_acc = gr.Button("마스크 확정")
                b_next = gr.Button("확정 후 다음 CG + 자동 제안")
            st4 = gr.Textbox(label="상태")
            with gr.Row():
                pos = gr.Textbox("1girl, solo", label="추가 프롬프트")
                den = gr.Slider(0.3, 1.0, 0.85, step=0.05, label="denoise")
                ls = gr.Slider(0.0, 1.5, 0.8, step=0.05, label="LoRA 강도")
            with gr.Row():
                steps = gr.Slider(10, 50, 28, step=1, label="steps")
                cfg = gr.Slider(1, 12, 6, step=0.5, label="cfg")
                ncand = gr.Slider(1, 8, 4, step=1, label="후보 수")
                seed = gr.Number(1234, precision=0, label="시드")
            b_gen = gr.Button("인페인팅 후보 생성 (ComfyUI 필요)")
            cgal = gr.Gallery(label="후보 (클릭해서 선택)", columns=4, height=420, format="png")
            idx = gr.State(None)
            b_conf = gr.Button("선택한 후보를 결과로 확정")
            b_load.click(ui_load_target, [tsel], [editor, st4])
            b_learn.click(ui_learn, [tsel, editor], st4)
            b_prop.click(ui_propose, [tsel], [editor, st4])
            b_acc.click(ui_accept, [tsel, editor], st4)
            b_next.click(ui_accept, [tsel, editor], st4).then(ui_next, [tsel, tchoices], [tsel, editor, st4])
            b_gen.click(ui_generate, [tsel, editor, pos, den, ls, steps, cfg, ncand, seed], [cgal, st4])
            cgal.select(ui_pick, None, idx)
            b_conf.click(ui_confirm, [tsel, idx], st4)

        with gr.Tab("5. 재암호화/적용"):
            b_exp = gr.Button("확정 결과를 같은 키로 재암호화 (output/ 에 출력)")
            ok = gr.Checkbox(False, label="게임 폴더에 직접 반영함을 확인 (원본은 backup/ 에 자동 보관)")
            b_app, b_res = gr.Button("게임에 적용"), gr.Button("백업에서 원본 복원")
            st5 = gr.Textbox(label="상태", lines=4)
            b_exp.click(ui_export, None, st5)
            b_app.click(ui_apply, [ok], st5)
            b_res.click(ui_restore, None, st5)

        b_sel.click(ui_select, [tr_t, tg_t], [st2, gal, tsel, tchoices])
    return demo


def main() -> None:
    """Gradio 서버를 로컬에 띄우고 독립 창(WebView2)에 표시한다. 창을 닫으면 서버도 종료한다.

    --browser 를 주거나 창을 열 수 없으면 기본 브라우저로 연다.
    """
    demo = build_ui()
    if "--browser" in sys.argv:
        demo.launch(inbrowser=True)
        return
    try:
        import webview
    except ImportError:
        print("[안내] pywebview 가 없어 브라우저로 엽니다. (pip install pywebview)")
        demo.launch(inbrowser=True)
        return
    _, url, _ = demo.launch(inbrowser=False, prevent_thread_lock=True)
    try:
        webview.create_window("모자이크 인페인팅 도구", url, width=1400, height=900, min_size=(1000, 700))
        webview.start()
    finally:
        demo.close()


if __name__ == "__main__":
    main()
