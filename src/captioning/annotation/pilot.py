"""小样本提示词实验；每次请求和费用均追加记录，支持续跑。"""

from __future__ import annotations

import argparse
import base64
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import time

from openai import OpenAI
from PIL import Image, ImageOps

from captioning.config import DEFAULT_CONFIG, load_config, project_path


RATES_CNY_PER_MILLION = {
    "qwen3.8-flash": (0.8, 2.7),
    "qwen3-vl-plus": (1.0, 10.0),
}
LIST_FIELDS = ("objects", "actions", "attributes", "relations", "visible_text", "uncertain_details")


def image_data_url(path: Path, max_side: int) -> str:
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=88, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def validate_annotation(raw: str) -> dict:
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError("JSON 顶层必须为对象")
    caption = value.get("caption_zh")
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError("caption_zh 必须为非空字符串")
    scene = value.get("scene")
    if not isinstance(scene, str):
        raise ValueError("scene 必须为字符串")
    for field in LIST_FIELDS:
        items = value.get(field)
        if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
            raise ValueError(f"{field} 必须为字符串列表")
    return {"caption_zh": caption.strip(), "scene": scene.strip(),
            **{field: [item.strip() for item in value[field] if item.strip()] for field in LIST_FIELDS}}


def completed_keys(path: Path) -> set[tuple[str, str, str, str]]:
    if not path.exists():
        return set()
    keys = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("status") == "ok":
                keys.add((record["sha256"], record["prompt_id"],
                          record.get("prompt_sha256", ""), record["model_requested"]))
    return keys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="小样本中文图像标注提示词实验")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--limit", type=int, default=2, help="使用样本清单的前 N 张；默认 2")
    parser.add_argument("--model", choices=sorted(RATES_CNY_PER_MILLION))
    parser.add_argument("--image", help="单独测试一张 Train 图片，如 Train/1.jpg")
    parser.add_argument("--prompts", nargs="+", default=["p01_basic", "p02_details", "p03_grounded"])
    parser.add_argument("--max-cost-cny", type=float, default=2.0, help="本次运行的费用上限")
    args = parser.parse_args(argv)
    if args.limit < 1 or args.max_cost_cny <= 0:
        parser.error("--limit 和 --max-cost-cny 必须大于零")
    key = os.getenv("DASHSCOPE_API_KEY")
    if not key:
        parser.error("缺少 DASHSCOPE_API_KEY 环境变量")
    config, root = load_config(args.config)
    annotation = config["annotation"]
    model = args.model or annotation["pilot_model"]
    sample_path = project_path(root, annotation["sample_path"])
    output = project_path(root, annotation["pilot_path"])
    prompts = {}
    for prompt_id in args.prompts:
        prompt_file = root / "prompts" / f"{prompt_id}.txt"
        prompts[prompt_id] = prompt_file.read_text(encoding="utf-8").strip()
    if args.image:
        wanted = args.image.replace("\\", "/")
        manifest_path = project_path(root, config["dataset"]["manifest_path"])
        matches = []
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["path"] == wanted:
                matches.append(record)
        if len(matches) != 1 or matches[0]["split"] != "train" or matches[0]["status"] != "ok":
            parser.error(f"未在可用 Train 清单中找到 {wanted}")
        samples = [matches[0]]
    else:
        samples = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines()[:args.limit]]
    done = completed_keys(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    client = OpenAI(api_key=key, base_url=annotation["base_url"], timeout=90.0, max_retries=2)
    spent = 0.0
    attempted = 0
    errors = 0
    with output.open("a", encoding="utf-8", newline="\n") as handle:
        for sample in samples:
            data_url = image_data_url(project_path(root, sample["path"]), annotation["max_image_side"])
            for prompt_id, prompt in prompts.items():
                prompt_sha256 = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                identity = (sample["sha256"], prompt_id, prompt_sha256, model)
                if identity in done:
                    continue
                if spent >= args.max_cost_cny:
                    print(f"达到本次费用上限：¥{spent:.4f}")
                    return 0
                record = {"status": "error", "image_id": sample["image_id"], "path": sample["path"],
                          "sha256": sample["sha256"], "prompt_id": prompt_id,
                          "prompt_sha256": prompt_sha256,
                          "model_requested": model, "temperature": annotation["temperature"],
                          "seed": config["project"]["seed"], "timestamp_unix": time.time()}
                attempted += 1
                try:
                    response = client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ]}],
                        response_format={"type": "json_object"},
                        temperature=annotation["temperature"],
                        max_tokens=annotation["max_output_tokens"],
                        seed=config["project"]["seed"],
                        extra_body={"enable_thinking": False},
                    )
                    raw = response.choices[0].message.content or ""
                    usage = response.usage
                    input_tokens = usage.prompt_tokens if usage else 0
                    output_tokens = usage.completion_tokens if usage else 0
                    input_rate, output_rate = RATES_CNY_PER_MILLION[model]
                    cost = (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
                    spent += cost
                    record.update(model_returned=response.model, request_id=response.id,
                                  finish_reason=response.choices[0].finish_reason,
                                  input_tokens=input_tokens, output_tokens=output_tokens,
                                  estimated_cost_cny=cost, raw_response=raw)
                    record["annotation"] = validate_annotation(raw)
                    record["status"] = "ok"
                    done.add(identity)
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                    errors += 1
                record["elapsed_seconds"] = round(time.time() - record["timestamp_unix"], 3)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"{sample['image_id']} {prompt_id} {model} {record['status']} 累计¥{spent:.4f}")
    print(f"本次尝试 {attempted} 次，估算费用 ¥{spent:.4f}；结果：{output}")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
