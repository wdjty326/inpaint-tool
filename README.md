# RPG Maker CG 모자이크 인페인팅 도구 - 사용 가이드

RPG Maker MV/MZ 게임의 암호화된 CG(`.png_`, `.rpgmvp` 등)를 입력받아 아래 순서로 처리합니다.

```
암호화 CG → ①복호화 → ②학습용 CG 선택 → ③LoRA 학습 → ④모자이크 마스크 → ⑤ComfyUI 인페인팅 → ⑥같은 키로 재암호화
```

- 게임 1개 = 프로젝트 1개입니다. 학습한 LoRA는 해당 게임(작가) 화풍 전용입니다.
- 범위: RPG Maker MV/MZ의 **이미지**만 다룹니다. 오디오·데이터 파일, 다른 엔진, 일반 이미지 폴더 입력은 지원하지 않습니다.

---

## 1. 준비물

| 기능 | 필요한 것 |
|---|---|
| 복호화, 데이터셋, 마스크, 재암호화 | 이 폴더의 Python 환경만 있으면 됩니다. |
| 인페인팅 | 실행 중인 **ComfyUI**와 **SDXL 체크포인트**(`models/checkpoints`) |
| LoRA 학습, WD14 태깅 | **kohya sd-scripts** (Python 3.10/3.11 가상환경, PyTorch CUDA 12.8 이상) |

외부 프로그램(ComfyUI, kohya)은 이 도구가 설치하지 않습니다. 필요한 단계에서 설치 여부를 점검하고, 없으면 가이드를 보여줍니다.

### 1-1. 이 도구 설치

```
cd D:\MosaicInpaintTool
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

### 1-2. 외부 도구 설치 확인과 경로 설정

```
.venv\Scripts\python -m inpaint_tool check
```

`NG`로 나온 항목은 가이드를 따라 설치한 뒤, 앱 폴더의 `tools.json`에 경로를 적습니다. (UI의 "0. 환경/설정" 탭에서도 저장할 수 있습니다.)

```json
{
  "comfyui_url": "http://127.0.0.1:8188",
  "comfyui_dir": "D:/Users/me/ComfyUI",
  "kohya_dir": "D:/kohya/sd-scripts",
  "kohya_python": "D:/kohya/sd-scripts/venv/Scripts/python.exe",
  "base_checkpoint": "your_sdxl_model.safetensors"
}
```

| 키 | 설명 |
|---|---|
| `comfyui_url` | 실행 중인 ComfyUI 주소 (기본 `http://127.0.0.1:8188`) |
| `comfyui_dir` | `models` 폴더가 있는 ComfyUI 폴더. 체크포인트 확인과 LoRA 설치에 쓰입니다. |
| `kohya_dir` | `sdxl_train_network.py`가 있는 sd-scripts 폴더 |
| `kohya_python` | kohya 가상환경의 `python.exe` |
| `base_checkpoint` | `models/checkpoints` 안의 SDXL 체크포인트 파일명. 학습과 인페인팅에 같은 파일을 씁니다. |

RTX 50 시리즈는 PyTorch가 CUDA 12.8 이상 빌드여야 합니다. ComfyUI는 인페인팅에 기본 노드만 쓰므로 커스텀 노드를 설치할 필요가 없습니다.

### 1-3. 외부 도구 자동 구성 (권장)

ComfyUI와 kohya를 직접 설치하기 번거롭다면 `uv`로 이 폴더(`runtime/`) 안에 격리 설치할 수 있습니다.
시스템 Python과 기존에 설치된 ComfyUI/kohya_ss는 건드리지 않습니다.

```
.venv\Scripts\python -m inpaint_tool setup all --dry-run   # 실행 계획만 보기
.venv\Scripts\python -m inpaint_tool setup all             # 설치 (확인 질문 후 진행, --yes 로 생략)
.venv\Scripts\python -m inpaint_tool setup comfyui         # ComfyUI 만
.venv\Scripts\python -m inpaint_tool setup kohya           # kohya 만
```

UI의 "0. 환경/설정" 탭에도 같은 기능의 **환경 자동 구성(설치)** 버튼이 있습니다.

| 구성요소 | 위치 | Python | 비고 |
|---|---|---|---|
| ComfyUI | `runtime/comfyui` | 3.13 | PyTorch **cu130** (RTX 50은 CUDA 13.0 미만이면 느림). 포트 **8288** (기존 8188 ComfyUI와 충돌 방지). 로그: `runtime/logs/comfyui.log` |
| kohya sd-scripts | `runtime/sd-scripts` | 3.11 | PyTorch cu128 (kohya 공식 권장). GUI 패키지 kohya_ss는 필요 없음 |

**ComfyUI 서버 실행/종료** (인페인팅 시 꺼져 있으면 자동으로 시작되므로 보통은 직접 켤 필요가 없습니다)

```
.venv\Scripts\python -m inpaint_tool comfyui start    # 백그라운드로 시작 (이 창을 닫아도 계속 실행)
.venv\Scripts\python -m inpaint_tool comfyui status   # 실행 여부 확인
.venv\Scripts\python -m inpaint_tool comfyui stop     # 종료
.venv\Scripts\python -m inpaint_tool comfyui serve    # 이 창에서 실행 (Ctrl+C 로 종료, 로그가 화면에 출력)
```

UI의 "0. 환경/설정" 탭에도 **ComfyUI 시작 / 종료 / 상태** 버튼이 있습니다.

- 필요한 것: `uv`, `git` (없으면 설치 명령을 알려 줍니다). Python은 uv가 알아서 받습니다.
- 용량/시간: 약 10~15GB(PyTorch CUDA 12.8 빌드 포함), 20~40분.
- 설치가 끝나면 PyTorch가 GPU를 인식하는지 자동 검증하고, 성공하면 `tools.json`을 갱신합니다.
- **체크포인트는 설치하지 않습니다.** SDXL `.safetensors`를 `runtime/comfyui/models/checkpoints/`에 넣으세요. 파일이 하나면 `base_checkpoint`가 자동으로 설정되고, 여러 개면 `tools.json`에 직접 적습니다.
- 앱을 켜는 것만으로는 아무것도 설치되지 않습니다. 설치는 위 명령이나 버튼을 직접 실행했을 때만 일어납니다.
- 이미 쓰는 ComfyUI/kohya가 있다면 `setup` 없이 `tools.json`에 그 경로를 적어도 됩니다.

---

## 2. 실행

```
cd D:\MosaicInpaintTool
.\run.bat
```

`run.bat`은 `.venv`의 Python으로 앱을 실행합니다. 직접 실행하려면 `.venv\Scripts\python app.py`를 쓰세요. 창을 닫으면 앱이 종료됩니다. 기본 브라우저로 열려면 `run.bat --browser`를 쓰세요. pywebview가 없거나 창을 열 수 없을 때도 브라우저로 열립니다.
시스템의 `python app.py`로 실행하면 패키지가 설치되어 있지 않아 `No module named 'gradio'` 오류가 납니다. (PowerShell에서 `.venv\Scripts\Activate.ps1`로 가상환경을 활성화한 뒤에는 `python app.py`도 됩니다.)

독립 창(Edge WebView2)이 열리면 위쪽 탭을 **0 → 5 순서대로** 진행합니다. 인페인팅 전에 ComfyUI를 먼저 실행해 두세요.

---

## 3. 단계별 사용법

### 탭 1. 프로젝트/입수 (복호화)

1. **프로젝트 폴더**: 결과물이 저장될 폴더입니다. 예: `D:/MosaicInpaintTool/projects/abukuma`
2. **게임 폴더**: `Game.exe`와 `data` 폴더가 있는 곳입니다. (MV의 `www` 폴더 구조도 자동으로 찾습니다.)
3. **trigger_token**: LoRA를 부르는 단어입니다. 게임별로 고유하게 정하세요. 예: `abukuma_style`
4. **프로젝트 열기/만들기**를 누릅니다. 이미 있는 프로젝트 폴더면 불러옵니다.
5. **입수할 하위 폴더**(기본 `img/pictures`)를 확인하고 **암호화 이미지 복호화**를 누릅니다.

결과:
- `source/`에 복호화된 PNG가 원래 폴더 구조대로 저장됩니다.
- `manifest.json`에 파일별 원본 헤더, 해시, 크기가 기록됩니다. 나중에 같은 키로 재암호화할 때 쓰입니다.
- 키는 게임의 `data/System.json`에서 자동으로 읽습니다.
- 표준과 다른 방식으로 암호화되어 복호화에 실패한 파일은 추측하지 않고 건너뛰며, 상태창에 목록이 나옵니다.

### 탭 2. CG 선택

패턴은 **게임 루트 기준 원본 경로**에 맞춰 적습니다. 한 줄에 하나씩 쓰고 `*`를 쓸 수 있습니다.

| 항목 | 용도 | 예시 |
|---|---|---|
| 학습용 CG 패턴 | 모자이크가 **없는** 스탠딩 CG | `img/pictures/01*/*` |
| 복원 대상 CG 패턴 | 모자이크가 있는 CG | `img/pictures/EV*/*` |

**선택 적용/미리보기**를 누르면 개수가 표시되고 학습용 CG 썸네일(최대 24장)이 보입니다. 복원 대상은 탭 4의 드롭다운 목록이 됩니다.

> 학습용으로 고른 이미지에는 모자이크가 없어야 합니다. 모자이크가 섞이면 LoRA가 모자이크를 학습합니다.

### 탭 3. LoRA 학습 (kohya 필요)

1. **데이터셋 생성**
   - 투명 배경은 회색에 합성하고 불투명 영역만 잘라 냅니다.
   - 같은 몸에 표정만 다른 차분 이미지는 자동으로 묶어 반복 횟수를 줄입니다. (끄려면 "표정 차분 그룹핑" 해제)
   - 캡션은 `trigger_token`(+ 입력한 추가 태그)으로 만들어집니다.
2. **WD14 태깅** (선택): 이미지별 태그를 캡션에 추가합니다. 이 단계는 kohya의 태거를 쓰며 `onnx`, `onnxruntime-gpu`가 필요합니다. 태깅을 생략해도 학습은 됩니다.
3. **학습 시작**: 목표 약 2,000스텝에 맞춰 에폭 수가 자동 계산됩니다. 로그가 아래 창에 흐릅니다.
   - 결과: `프로젝트/loras/<프로젝트명>_style*.safetensors` (에폭 중간 저장본 포함)
4. **ComfyUI에 설치/등록**: "목록 새로고침"으로 LoRA를 고르고 설치를 누르면 ComfyUI의 `models/loras`로 복사되고 프로젝트에 등록됩니다.

학습이 너무 오래 걸리거나 결과가 과하게 학습된 느낌이면 중간 에폭 파일을 골라 설치해 비교해 보세요.

### 탭 4. 마스크 / 인페인팅

#### (1) 첫 CG: 수동 마스크로 시그니처 학습
1. 복원 대상 CG를 고르고 **불러오기**를 누릅니다.
2. 브러시(빨강)로 모자이크 영역을 칠합니다. 영역을 **조금 넉넉하게** 칠해도 괜찮습니다.
3. **수동 마스크로 시그니처 학습**을 누릅니다. 모자이크 블록 크기(`p`)와 평탄도 허용치가 추정되어 프로젝트에 저장됩니다.
   - 실패하면 "블록 모자이크 구조를 찾지 못했다"고 나옵니다. 모자이크가 더 많이 포함되도록 영역을 키워서 다시 시도하세요.

#### (2) 이후 CG: 자동 제안 → 확인/수정
- **자동 제안**: 현재 CG에서 같은 블록 크기의 모자이크를 찾아 편집기에 마스크로 표시합니다. 상태창에 제안 방식이 나옵니다.
  - `detected`: 블록 패턴으로 찾음
  - `propagated`: 못 찾아서 이전 CG의 마스크를 이미지 정합으로 옮김 (같은 CG의 차분일 때)
  - `none`: 제안 없음 → 직접 칠하세요.
- 제안이 틀렸으면 브러시로 추가하거나 지우개로 지웁니다.
- **마스크 확정**: 현재 마스크를 `masks/`에 저장하고, 시그니처를 갱신하며, 다음 CG의 기준으로 삼습니다.
- **확정 후 다음 CG + 자동 제안**: 확정과 다음 CG 이동, 자동 제안을 한 번에 합니다. 반복 작업은 이 버튼 하나로 진행하면 됩니다.

#### (3) 인페인팅
| 항목 | 설명 |
|---|---|
| 추가 프롬프트 | `trigger_token`이 자동으로 앞에 붙습니다. 장면 설명 태그를 추가하세요. |
| denoise | 높을수록 모자이크를 많이 새로 그립니다. 기본 0.85, 색은 유지하고 디테일만 살리려면 0.6~0.75 |
| LoRA 강도 | 기본 0.8. 화풍이 약하면 올리고, 그림이 뭉개지거나 과하면 내립니다. |
| steps / cfg | 기본 28 / 6 |
| 후보 수 / 시드 | 시드를 하나씩 올려가며 후보를 만듭니다. |

1. **인페인팅 후보 생성**을 누릅니다. (ComfyUI가 실행 중이어야 합니다.)
2. 후보 갤러리에서 마음에 드는 것을 **클릭**해 선택합니다.
3. **선택한 후보를 결과로 확정**을 누르면 `results/`에 저장됩니다.

처리 방식:
- 마스크 주변만 잘라 작업 해상도(약 1024²)로 키워 생성하고, 부드러운 경계로 원본에 합성합니다.
- **마스크 밖 픽셀, 알파 채널, 이미지 해상도는 원본 그대로 유지됩니다.**
- 인페인팅에는 편집기에 표시된 현재 마스크가 쓰입니다. 확정 버튼을 누르지 않았어도 생성할 수 있습니다.

### 탭 5. 재암호화 / 적용

1. **확정 결과를 같은 키로 재암호화**: `results/`의 결과를 원본의 헤더와 키로 암호화해 `output/img/...`에 저장합니다. 경로, 파일명, 확장자는 게임 원본과 동일합니다.
   - 출력 전 자동 검증: 키 일치, 해상도 동일, 복호화 후 PNG로 열림. 하나라도 실패한 파일은 출력하지 않고 사유를 보여줍니다.
2. 게임에 넣는 방법 두 가지:
   - **수동**: `output/img` 폴더 내용을 게임 폴더의 `img`에 직접 복사합니다.
   - **게임에 적용**: 확인란을 체크하고 누르면 덮어쓸 원본을 `backup/`에 먼저 복사한 뒤 반영합니다. 최초 원본만 보관됩니다.
3. **백업에서 원본 복원**: 적용한 파일을 원래대로 되돌립니다.

---

## 4. 명령줄 사용 (선택)

```
python -m inpaint_tool check [train|inpaint]
python -m inpaint_tool init   <프로젝트폴더> <게임폴더> --token abukuma_style
python -m inpaint_tool import <프로젝트폴더> --subdir img/pictures
python -m inpaint_tool dataset <프로젝트폴더> --train "img/pictures/01*/*" --repeats 10
python -m inpaint_tool tag    <프로젝트폴더>      # WD14 태깅 (kohya 필요)
python -m inpaint_tool train  <프로젝트폴더>      # LoRA 학습 (kohya 필요)
python -m inpaint_tool export <프로젝트폴더>      # 재암호화 -> output/
python -m inpaint_tool apply  <프로젝트폴더>      # 게임 폴더에 반영 (자동 백업)
python -m inpaint_tool restore <프로젝트폴더>     # 백업에서 복원
```

마스크 작업과 인페인팅은 UI에서만 지원합니다. `tag`, `train`은 kohya가 없으면 설치 가이드를 출력하고 종료 코드 2로 끝납니다.

---

## 5. 프로젝트 폴더 구조

```
projects/<이름>/
  project.json     설정 (게임 경로, 선택 패턴, trigger_token, 등록된 LoRA, 모자이크 시그니처)
  manifest.json    복호화한 파일별 원본 헤더/해시/크기/알파
  source/          복호화된 PNG (원본 폴더 구조 유지)
  dataset/         학습 데이터셋 (kohya 형식) + dataset_report.json
  loras/           학습 결과 LoRA와 샘플 프롬프트
  masks/           확정한 마스크 (흑백 PNG)
  results/         확정한 인페인팅 결과 PNG
  output/img/...   재암호화 결과 (게임에 넣을 파일)
  backup/          '게임에 적용' 시 보관한 원본
```

---

## 6. 문제 해결

| 증상 | 확인할 것 |
|---|---|
| "System.json을 찾을 수 없습니다" | 게임 폴더에 `data/System.json`이 있는지 확인하세요. 게임 폴더 또는 그 하위 폴더를 지정하면 됩니다. |
| "encryptionKey가 없습니다" | 암호화되지 않은 게임입니다. 이 도구는 암호화 이미지를 입력으로 가정합니다. |
| 복호화에서 건너뛴 파일이 있음 | 표준이 아닌 암호화(커스텀 플러그인 등)입니다. 해당 파일은 처리하지 않습니다. |
| kohya_ss 실행 시 "The current version of python ... is not supported" | kohya_ss는 Python 3.10~3.11만 지원합니다. `D:\kohya_ss`에서 `gui-uv.bat`를 실행하면 `.python-version`(3.11)에 맞춰 Python과 의존성이 자동 구성됩니다. 완료 후 `tools.json`의 `kohya_python`을 `D:/kohya_ss/.venv/Scripts/python.exe`로 설정하세요. 3.14로 만든 기존 `venv` 폴더는 사용하지 마세요. |
| 시그니처 학습 실패 | 칠한 영역에 모자이크가 너무 적거나 블록이 불규칙합니다. 영역을 더 넓게 칠해 보세요. |
| 자동 제안이 비었거나 엉뚱함 | 블록 크기가 다른 CG일 수 있습니다. 직접 칠하고 "마스크 확정"을 누르면 시그니처가 갱신됩니다. |
| 인페인팅 시 설치 가이드가 뜸 | ComfyUI가 꺼져 있거나 체크포인트가 없습니다. `python -m inpaint_tool check inpaint`로 확인하세요. |
| LoRA가 ComfyUI 목록에 안 나옴 | ComfyUI를 새로고침하거나 재시작하세요. |
| 모자이크 경계에 이음새가 보임 | denoise를 낮추거나 LoRA 강도를 조정하세요. 마스크를 조금 더 넉넉하게 칠하는 것도 도움이 됩니다. |
| 재암호화에서 "해상도 불일치"로 거부됨 | 결과 이미지 크기가 원본과 다릅니다. 이 도구로 만든 결과는 크기가 같게 유지되므로, 외부 편집본이라면 원본 크기에 맞추세요. |
| "키가 입수 당시와 다릅니다" | 게임의 `System.json` 키가 바뀌었습니다. 다시 입수한 뒤 진행하세요. |

---

## 7. 처리 사양

### 암호화
| 항목 | 내용 |
|---|---|
| 키 | `data/System.json`(MV 배포판은 `www/data/System.json`)의 `encryptionKey` (32자리 hex = 16바이트) |
| 대상 | `.png_`, `.rpgmvp` 등 이미지. 오디오(`.ogg_`, `.m4a_`, `.rpgmvo`, `.rpgmvm`)는 처리하지 않습니다. |
| 판별 | 확장자가 아니라 파일 앞 16바이트 헤더(`RPGMV` 시그니처)로 판별합니다. |
| 복호화 | 16바이트 헤더 제거 → 본문 첫 16바이트를 키와 XOR → PNG 시그니처 확인 |
| 재암호화 | PNG 본문 첫 16바이트를 키와 XOR → 입수 때 보관한 원본 16바이트 헤더를 앞에 붙임 → 원래 확장자로 저장 |

재암호화는 `manifest.json`의 헤더·상대경로·확장자를 기준으로 하므로, 복호화 직후 재암호화하면 원본과 바이트 단위로 동일합니다. 출력 전에는 키가 입수 때와 같은지, 해상도가 원본과 같은지, 복호화 후 PNG로 열리는지 검증하며 하나라도 실패하면 그 파일은 출력하지 않습니다.

### 데이터셋과 학습
- 투명 배경은 회색에 합성하고 불투명 영역 bbox로 자른 뒤 긴 변을 SDXL 버킷(약 1024)에 맞춥니다.
- 같은 몸 다른 표정 차분은 묶어 그룹당 반복 횟수를 줄입니다. 묶지 않으면 특정 포즈에 과적합됩니다.
- 기본 학습 설정은 `inpaint_tool/train.py`의 프리셋(SDXL, network_dim 32, 1024 해상도, bf16, gradient checkpointing, AdamW8bit)입니다. 에폭마다 저장하므로 중간 에폭을 골라 비교할 수 있습니다.
- PyTorch는 CUDA 12.8 이상 빌드여야 합니다(RTX 50 시리즈).

### 인페인팅
- ComfyUI **기본 노드만** 씁니다: `CheckpointLoaderSimple` → `LoraLoader` → `CLIPTextEncode`×2 → `LoadImage`/`LoadImageMask` → `InpaintModelConditioning` → `KSampler` → `VAEDecode` → `SaveImage`. 커스텀 노드는 필요 없습니다.
- 크롭과 합성은 Python(`inpaint.py`)에서 직접 합니다. 마스크는 블록 크기에 비례해 확장(dilate)한 뒤 가장자리를 블러합니다.
- 모자이크에도 저주파 색 정보는 남아 있으므로 denoise는 0.75~0.9로 시작합니다.
- 해상도와 알파를 원본과 같게 유지하는 이유는, 달라지면 게임에서 그림 위치가 어긋나기 때문입니다.

### 자동 마스크 제안 (블록 모자이크)
1. 수동 마스크에서 블록 크기 p, 그리드 오프셋, 블록 내부 분산 임계값(시그니처)을 추정합니다.
2. 다른 CG에서 p 후보와 오프셋을 탐색해, 블록 내부 분산이 거의 0이고 인접 블록과 색이 다른 영역을 찾습니다.
3. 모폴로지 연산과 연결 요소 필터로 후보를 만들고, 평탄한 배경·단색 피부 같은 오탐은 인접 블록 간 색 변화로 거릅니다.
4. 찾지 못하면(비정수 배율 리사이즈 등) 이전 CG의 마스크를 이미지 정합으로 옮기고(`propagated`), 그것도 안 되면 수동으로 돌아갑니다.

## 8. 안전 원칙과 한계

- 게임 폴더는 기본적으로 읽기 전용입니다. 반영은 사용자가 "게임에 적용"을 직접 실행할 때만 하며, 항상 원본을 먼저 백업합니다.
- 자동 마스크 제안은 **블록 모자이크**만 지원합니다. 블러, 검은 막대, 빛 수정 등은 자동 탐지 대상이 아니지만, 직접 칠한 마스크로는 인페인팅할 수 있습니다.
- 자동 제안은 확인/수정을 전제로 합니다. 모자이크가 배경과 맞닿은 가장자리에서는 마스크가 블록 1개 정도 넓게 잡힐 수 있습니다.
- 생성 결과의 품질은 체크포인트와 LoRA 학습 데이터에 좌우됩니다. 학습용 CG가 적거나 한 포즈에 치우치면 결과가 어색할 수 있습니다.

---

## 9. 테스트

```
.venv\Scripts\python -m pytest -q
.venv\Scripts\python tests\validate_against_comfyui.py   # 실행 중인 ComfyUI에 워크플로 스키마 검증 (생성은 하지 않음)
```

테스트는 기본적으로 예시 게임 폴더의 `img/pictures`를 사용합니다. 다른 게임 폴더로 바꾸려면 환경변수 `GAME_DIR`을 지정하세요. 모의 ComfyUI 서버를 쓰는 테스트가 있어 체크포인트 없이도 전체 흐름을 검증할 수 있습니다.
