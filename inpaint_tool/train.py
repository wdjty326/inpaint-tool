"""kohya sd-scripts 로 SDXL LoRA 를 학습한다 (외부 프로세스 호출).

이 모듈은 명령줄을 만들고 실행/로그 중계만 한다. 외부 도구 존재 여부는 deps.require_or_exit('train') 로 먼저 확인한다.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Iterator

from .project import Project
from .settings import load_tools

PRESET_SDXL = {
    "network_dim": 32,
    "network_alpha": 16,
    "resolution": "1024,1024",
    "batch_size": 1,
    "learning_rate": 1e-4,
    "target_steps": 2000,
    "optimizer": "AdamW8bit",
    "seed": 42,
}


def epochs_for(total_repeated_images: int, batch_size: int, target_steps: int) -> int:
    steps_per_epoch = max(1, math.ceil(total_repeated_images / batch_size))
    return max(1, round(target_steps / steps_per_epoch))


def checkpoint_path(tools: dict) -> Path:
    return Path(tools["comfyui_dir"]) / "models" / "checkpoints" / tools["base_checkpoint"]


def lora_name(project: Project) -> str:
    return re.sub(r"[^0-9A-Za-z_\-]", "_", project.root.name) + "_style"


def write_sample_prompts(project: Project, tags: str = "1girl, solo, standing, full body") -> Path:
    token = project.config["trigger_token"]
    p = project.loras_dir / "sample_prompts.txt"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"{token}, {tags} --w 768 --h 1024 --s 25 --l 6 --d 1\n", encoding="utf-8")
    return p


def validate_dataset(dataset_dir: Path, min_side: int = 64) -> None:
    """kohya 버킷 계산을 깨뜨리는 너무 작은 이미지가 있으면 원인을 설명하는 오류를 낸다."""
    from PIL import Image
    bad = []
    for f in sorted(Path(dataset_dir).glob("*/*.png")):
        with Image.open(f) as im:
            if min(im.size) < min_side:
                bad.append(f"{f.parent.name}/{f.name} {im.size}")
    if bad:
        raise ValueError(
            f"데이터셋에 너무 작은 이미지가 {len(bad)}장 있습니다 (짧은 변 {min_side}px 미만): " + ", ".join(bad[:5])
            + "\n오래된 데이터셋입니다. 앱을 재시작한 뒤 '데이터셋 생성'을 다시 실행하세요 (부품 레이어는 자동 제외됩니다).")


def build_train_command(project: Project, tools: dict | None = None, preset: dict | None = None,
                        total_repeated_images: int | None = None) -> list[str]:
    tools = tools or load_tools()
    validate_dataset(project.dataset_dir)
    pr = dict(PRESET_SDXL, **(preset or {}))
    if total_repeated_images is None:
        rep = json.loads((project.dataset_dir / "dataset_report.json").read_text(encoding="utf-8"))
        total_repeated_images = rep["total_repeated"]
    epochs = epochs_for(total_repeated_images, pr["batch_size"], pr["target_steps"])
    kd = Path(tools["kohya_dir"])
    prompts = write_sample_prompts(project)
    return [
        tools["kohya_python"], "-m", "accelerate.commands.launch",
        "--num_cpu_threads_per_process", "2", "--mixed_precision", "bf16",
        str(kd / "sdxl_train_network.py"),
        "--pretrained_model_name_or_path", str(checkpoint_path(tools)),
        "--train_data_dir", str(project.dataset_dir),
        "--output_dir", str(project.loras_dir),
        "--output_name", lora_name(project),
        "--caption_extension", ".txt",
        "--network_module", "networks.lora",
        "--network_dim", str(pr["network_dim"]), "--network_alpha", str(pr["network_alpha"]),
        "--network_train_unet_only",
        "--resolution", pr["resolution"],
        "--enable_bucket", "--bucket_no_upscale",  # no_upscale 이면 min/max_bucket_reso 는 무시된다
        "--train_batch_size", str(pr["batch_size"]),
        "--max_train_epochs", str(epochs), "--save_every_n_epochs", str(max(1, epochs // 10)),
        "--learning_rate", str(pr["learning_rate"]),
        "--optimizer_type", pr["optimizer"],
        "--lr_scheduler", "cosine", "--lr_warmup_steps", "50",
        "--mixed_precision", "bf16", "--save_precision", "fp16", "--no_half_vae",
        "--gradient_checkpointing", "--sdpa",
        "--cache_latents", "--cache_latents_to_disk",
        "--shuffle_caption", "--keep_tokens", "1",
        "--seed", str(pr["seed"]),
        "--sample_prompts", str(prompts), "--sample_every_n_epochs", str(max(1, epochs // 10)),
        "--sample_sampler", "euler_a",
    ]


def build_wd14_command(project: Project, tools: dict | None = None, thresh: float = 0.35) -> list[str]:
    tools = tools or load_tools()
    kd = Path(tools["kohya_dir"])
    return [
        tools["kohya_python"], str(kd / "finetune" / "tag_images_by_wd14_tagger.py"),
        "--onnx", "--repo_id", "SmilingWolf/wd-swinv2-tagger-v3",
        "--batch_size", "4", "--thresh", str(thresh),
        "--caption_extension", ".txt", "--caption_separator", ", ", "--remove_underscore",
        "--append_tags", str(project.dataset_dir),
    ]


def run_streaming(cmd: list[str], cwd: str | Path | None = None) -> Iterator[str]:
    """명령을 실행하며 로그를 한 줄씩 돌려준다. 비정상 종료면 마지막에 예외를 던진다."""
    # 파이프로 연결된 자식 Python 은 Windows 기본 코드페이지(cp949)로 출력해 kohya 의 일본어 로그에서 죽는다. UTF-8 강제.
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    for line in proc.stdout:
        yield line.rstrip("\n")
    code = proc.wait()
    if code != 0:
        raise RuntimeError(f"프로세스가 비정상 종료했습니다 (exit {code}): {cmd[0]}")


def install_lora(project: Project, lora_file: Path, tools: dict | None = None) -> str:
    """학습된 LoRA 를 ComfyUI models/loras 로 복사하고 project.json 에 등록한다. 파일명을 돌려준다."""
    import shutil
    tools = tools or load_tools()
    dst_dir = Path(tools["comfyui_dir"]) / "models" / "loras"
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / Path(lora_file).name
    shutil.copy2(lora_file, dst)
    project.config["lora"] = dst.name
    project.save()
    return dst.name
