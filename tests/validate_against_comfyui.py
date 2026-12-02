"""실행 중인 실제 ComfyUI 에 대해 워크플로 스키마를 검증한다 (생성은 실행하지 않음).

1) 각 노드 class_type 이 존재하고, 우리가 넘기는 입력 이름이 모두 유효하며, 필수 입력이 빠지지 않았는지
2) /prompt 검증 응답에서 '체크포인트/이미지 파일 없음' 외의 오류가 없는지
사용:  python tests/validate_against_comfyui.py [url]
"""
import json
import sys

import requests

sys.path.insert(0, ".")
from inpaint_tool.comfy import build_inpaint_workflow  # noqa: E402

url = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8188").rstrip("/")
wf = build_inpaint_workflow(ckpt="__none__.safetensors", image_name="__none__.png", mask_name="__none__.png",
                            positive="p", negative="n", seed=1, lora="__none__.safetensors")
problems = []
for nid, node in wf.items():
    ct = node["class_type"]
    info = requests.get(f"{url}/object_info/{ct}", timeout=10).json().get(ct)
    if not info:
        problems.append(f"{nid}:{ct} 노드가 서버에 없음")
        continue
    req = set(info["input"].get("required", {}))
    opt = set(info["input"].get("optional", {}))
    given = set(node["inputs"])
    if given - req - opt:
        problems.append(f"{nid}:{ct} 알 수 없는 입력 {sorted(given - req - opt)}")
    if req - given:
        problems.append(f"{nid}:{ct} 필수 입력 누락 {sorted(req - given)}")
print("스키마 검사:", "OK" if not problems else problems)

r = requests.post(f"{url}/prompt", json={"prompt": wf, "client_id": "validate"}, timeout=30)
print("POST /prompt ->", r.status_code)
body = r.json()
if r.status_code == 200:
    print("!! 서버가 실행을 받아들였습니다 (예상 밖)")
else:
    errs = body.get("node_errors", {})
    for nid, e in errs.items():
        for x in e.get("errors", []):
            print(f"  node {nid} {e.get('class_type')}: {x.get('type')} - {x.get('extra_info', {}).get('input_name', '')}")
    print("top:", json.dumps(body.get("error", {}), ensure_ascii=False)[:300])
