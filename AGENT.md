# AGENT.md

RPG Maker MV/MZ 게임의 암호화 CG(`.png_`, `.rpgmvp`)를 복호화 → LoRA 학습 → 모자이크 마스크 → ComfyUI 인페인팅 → 같은 키로 재암호화하는 도구. 게임 1개 = 프로젝트 1개, LoRA는 해당 게임(작가) 화풍 전용.

사용법과 처리 사양(암호화, 학습, 인페인팅, 마스크 제안)은 `README.md`, 프롬프트 작성은 `prompts/PROMPT_GUIDE.md`를 본다(`prompts/`는 git 제외 대상). 이 문서는 에이전트가 코드를 고칠 때 지킬 규칙만 적는다.

## 명령

모든 명령은 `D:\MosaicInpaintTool`에서 `.venv`의 Python으로 실행한다. 시스템 Python(3.14)에는 의존성이 없다.

```
.venv\Scripts\python -m pytest -q                 # 전체 테스트 (ComfyUI/kohya 없이 통과해야 함)
.venv\Scripts\python tests\validate_against_comfyui.py   # 실행 중인 ComfyUI에 워크플로 스키마만 검증 (생성 안 함)
.venv\Scripts\python -m inpaint_tool check [train|inpaint]   # 외부 도구 점검
.\run.bat                                          # Gradio UI (app.py)
```

- 테스트 일부는 예시 게임 폴더(`img/pictures`)를 읽는다. 다른 경로는 `GAME_DIR` 환경변수로 지정한다.
- `run.bat`은 cmd가 OEM 코드 페이지로 읽으므로 **ASCII만** 쓴다.
- `tools.json`은 로컬 경로 설정이다(환경별 값). 임의로 덮어쓰지 않는다.

## 구조

| 파일 | 역할 |
|---|---|
| `app.py` | Gradio UI. 로직 없이 `Session`을 호출만 한다. `main()`이 로컬 Gradio 서버를 pywebview 창에 띄운다(`--browser`면 브라우저). |
| `inpaint_tool/session.py` | UI가 부르는 작업 로직 (Gradio와 분리해 테스트 가능하게 둔 층) |
| `inpaint_tool/__main__.py` | CLI (`check/init/import/dataset/tag/train/export/apply/restore/setup/comfyui`) |
| `rpgm_crypto.py` | 복호화/재암호화, `System.json` 키 로드 |
| `project.py` | 프로젝트 폴더, `manifest.json`, 입수/출력/적용/복원 |
| `dataset.py`, `train.py` | kohya 데이터셋 생성, WD14 태깅, 학습 명령 |
| `mask.py` | 블록 모자이크 시그니처 추정, 탐지, 마스크 전파 |
| `inpaint.py`, `comfy.py` | 크롭→생성→합성, ComfyUI 클라이언트와 워크플로 |
| `comfy_proc.py`, `setup_env.py`, `deps.py`, `settings.py` | ComfyUI 프로세스, 격리 설치(`runtime/`), 의존성 점검, `tools.json` |
| `safety.py` | 성인 캐릭터 전용 안전장치 |

새 기능은 UI(`app.py`)가 아니라 `Session`/하위 모듈에 먼저 두고 테스트한다.

## 지켜야 할 불변식

1. **외부 도구를 자동 설치하지 않는다.** ComfyUI, kohya는 사용자가 `setup` 명령이나 버튼을 직접 실행할 때만 설치한다. 앱 실행/단계 실행 중에는 `deps.require_or_exit`로 점검하고, 없으면 설치 가이드를 출력하고 종료(코드 2)한다. 체크포인트는 어떤 경우에도 내려받지 않는다.
2. **게임 폴더는 기본 읽기 전용.** 쓰기는 "게임에 적용"(`apply`)뿐이며, 덮어쓰기 전에 `backup/`에 최초 원본을 먼저 복사한다. `restore`는 그 백업에서만 되돌린다.
3. **암호화 판별은 확장자가 아니라 헤더 시그니처(`RPGMV`)로 한다.** 복호화 결과가 PNG가 아니면(키 불일치, 커스텀 암호화) 추측하지 않고 건너뛰어 목록으로 보고한다.
4. **재암호화는 원본 16바이트 헤더와 같은 키를 쓴다.** 출력 전 검증(키 일치, 해상도 동일, 복호화 후 PNG 열림) 중 하나라도 실패하면 그 파일은 출력하지 않고 사유를 보여준다. 경로, 파일명, 확장자는 원본과 동일하게 유지한다.
5. **인페인팅은 마스크 밖 픽셀, 알파 채널, 이미지 해상도를 바꾸지 않는다.** 마스크 주변만 크롭해 생성하고 부드러운 경계로 합성한다.
6. **자동 마스크 제안은 블록 모자이크만 대상**이며 항상 사용자 확인/수정을 전제로 한다. 탐지 실패는 `MosaicNotFound` 등으로 명시하고 조용히 빈 마스크를 만들지 않는다.
7. **`safety.py`의 성인 전용 안전장치를 약화하거나 우회하지 않는다.** 프롬프트(`inpaint_candidates`), 태깅 결과, 학습 캡션(`build_train_command`) 세 곳의 검사와, 사용자가 지울 수 없는 네거티브 프롬프트 추가(`compose_negative`)를 유지한다. 새 입력 경로(새 프롬프트/캡션 출처)를 만들면 같은 검사를 거치게 한다.
8. **게임/작가 정보는 `tools.json`에 넣지 않는다.** 그런 값은 프로젝트의 `project.json`에 둔다. `tools.json`은 앱 전역의 외부 도구 경로만 담는다.

## 설계 결정

- 도구 코드에 특정 게임명, 작가, 경로를 넣지 않는다. 예시 게임(阿武隈幻桃記)은 검증용 프로젝트일 뿐이다. 게임별 값은 `project.json`에 둔다.
- 학습 백엔드는 kohya 하나, 모델은 SDXL만 구현한다. 두 번째가 실제로 필요해질 때 추상화한다. 모델별 프리셋 파일은 만들지 않았다(학습 프리셋은 `train.py`, 워크플로는 `comfy.build_inpaint_workflow`가 코드로 생성).
- 프로젝트 저장소는 폴더 하나와 `project.json`, `manifest.json`뿐이다. DB를 쓰지 않는다.
- 크롭/합성은 ComfyUI 커스텀 노드(Inpaint Crop & Stitch)가 아니라 `inpaint.py`에서 한다. 노드 버전 의존을 없애고 단위 테스트를 가능하게 하기 위해서다.
- ComfyUI, kohya, 앱의 Python 환경은 분리한다(의존성 충돌 방지).
- 학습용 CG에는 모자이크가 없다고 사용자가 보증하는 것으로 본다. 섞이면 LoRA가 모자이크를 학습한다.

## 코드 규칙

- Python, `from __future__ import annotations`, 모듈 상단 docstring으로 목적을 적는다. 기존 주석/메시지는 한국어이므로 사용자에게 보이는 문구는 한국어로 쓴다.
- 도메인 오류는 전용 예외(`CryptoError`, `MosaicNotFound`, `ComfyError`, `AdultOnlyError`)로 던지고, UI/CLI 경계에서만 메시지로 바꾼다.
- 의존성은 `requirements.txt`(numpy, pillow, opencv-python-headless, scipy, requests, gradio, pytest)에 있는 것만 쓴다. torch 등 무거운 패키지는 이 환경에 추가하지 않는다(GPU 작업은 ComfyUI/kohya의 별도 venv가 담당).
- 경로는 `pathlib.Path`, 파일 입출력은 인코딩을 명시(`utf-8`). Windows 경로를 가정하되 구분자를 하드코딩하지 않는다.
- `runtime/`(설치된 ComfyUI, sd-scripts, 로그)과 `projects/`(사용자 데이터), `.venv/`는 산출물이다. 수정, 삭제, 커밋 대상으로 다루지 않는다.

## 테스트

- 외부 도구 없이 전체 흐름을 검증하도록 `tests/mock_comfy.py`(모의 ComfyUI 서버)를 쓴다. ComfyUI 호출 코드를 바꾸면 모의 서버와 `test_pipeline_e2e.py`를 함께 맞춘다.
- 암호화/복호화, 마스크 추정, 프로젝트 출력을 바꿨다면 해당 `tests/test_*.py`를 먼저 돌리고 마지막에 전체를 돌린다.
- 모자이크 테스트 데이터는 `test_mask.synth_mosaic`으로 합성한다. 실제 게임 CG를 저장소에 복사하지 않는다.

## 검증 현황

- 암복호화: 예시 게임 `img/pictures`의 암호화 이미지 전체가 복호화→재암호화 시 원본과 바이트 동일.
- 마스크: 합성 모자이크(블록 6~24)에서 블록 크기 추정 40/40, 영역 IoU 평균 0.83~0.96, 모자이크 없는 원본 10장 오탐 0건.
- 통합: 모의 ComfyUI로 입수→마스크→인페인팅→재암호화→복호화 end-to-end 통과(마스크 밖 픽셀, 알파, 해상도 보존).
- ComfyUI에 대해서는 워크플로가 서버 스키마 검증을 통과했다. 실제 생성은 체크포인트가 없어 못 했다.

## 아직 검증되지 않은 부분

실제 ComfyUI 생성, kohya 학습과 WD14 플래그(학습 명령은 생성과 단위 테스트만 했고, 플래그 이름은 설치 후 첫 실행에서 확인이 필요하다), MZ 등 다른 RPG Maker 게임 호환(코드 수정 없이 프로젝트 생성부터 재암호화까지 되는지), 브라우저에서의 브러시 마스크 입력은 실환경에서 확인된 적이 없다. 이 영역을 고칠 때는 "테스트 통과"와 "실제로 동작 확인"을 구분해서 보고한다.
