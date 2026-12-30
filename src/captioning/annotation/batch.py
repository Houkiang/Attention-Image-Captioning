"""按选定提示词为 Train/Val 生成中文标注，支持续跑、去重与费用停机。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

from openai import OpenAI

from captioning.annotation.pilot import RATES_CNY_PER_MILLION, image_data_url, validate_annotation
from captioning.config import DEFAULT_CONFIG, load_config, project_path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="批量生成 Train/Val 中文图片描述")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    parser.add_argument("--prompt")
    parser.add_argument("--model", choices=sorted(RATES_CNY_PER_MILLION))
    parser.add_argument("--limit", type=int, help="本次最多处理的图片数量，适合试运行")
    parser.add_argument("--max-cost-cny", type=float, help="本次运行额外费用上限")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于零")
    if args.max_cost_cny is not None and args.max_cost_cny <= 0:
        parser.error("--max-cost-cny 必须大于零")
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        parser.error("缺少 DASHSCOPE_API_KEY 环境变量")

    config, root = load_config(args.config)
    settings = config["annotation"]
    prompt_id = args.prompt or settings["full_prompt"]
    model = args.model or settings["full_model"]
    prompt = (root / "prompts" / f"{prompt_id}.txt").read_text(encoding="utf-8").strip()
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    splits = ("train", "val") if args.split == "all" else (args.split,)
    outputs = {split: project_path(root, settings[f"{split}_path"]) for split in splits}
    previous = {split: read_jsonl(path) for split, path in outputs.items()}
    for split, records in previous.items():
        for record in records:
            if (record.get("status") == "ok" and record.get("annotation_source") != "manual_visual_review"
                    and (record.get("prompt_sha256"), record.get("model_requested")) != (prompt_hash, model)):
                parser.error(f"{outputs[split]} 中已有不同提示词或模型的标注；请另存该文件后再运行")
    known_by_path = {record["path"]: record for records in previous.values()
                     for record in records if record.get("status") == "ok"}
    known_by_hash = {record["sha256"]: record for records in previous.values()
                     for record in records if record.get("status") == "ok"}
    manifest = read_jsonl(project_path(root, config["dataset"]["manifest_path"]))
    images = [record for record in manifest if record["split"] in splits and record["status"] == "ok"]
    if args.limit is not None:
        images = images[:args.limit]

    ledger_paths = {project_path(root, settings[name]) for name in ("pilot_path", "train_path", "val_path")}
    historical_cost = sum(record.get("estimated_cost_cny", 0) for path in ledger_paths for record in read_jsonl(path))
    if historical_cost >= settings["stop_cny"]:
        parser.error(f"累计估算费用 ¥{historical_cost:.2f} 已达到停机线 ¥{settings['stop_cny']:.2f}")
    client = OpenAI(api_key=api_key, base_url=settings["base_url"], timeout=90.0, max_retries=2)
    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    handles = {split: path.open("a", encoding="utf-8", newline="\n") for split, path in outputs.items()}
    spent = 0.0
    attempted = 0
    reused = 0
    errors = 0
    consecutive_errors = 0
    warned = False
    try:
        for image in images:
            split = image["split"]
            path = image["path"]
            if path in known_by_path:
                if known_by_path[path]["sha256"] != image["sha256"]:
                    raise ValueError(f"图片内容已变化：{path}；请重新审计并核对标注")
                continue
            source = known_by_hash.get(image["sha256"])
            record = {
                "status": "error", "split": split, "image_id": image["image_id"],
                "path": path, "sha256": image["sha256"], "prompt_id": prompt_id,
                "prompt_sha256": prompt_hash, "model_requested": model,
                "temperature": settings["temperature"], "seed": config["project"]["seed"],
                "max_image_side": settings["max_image_side"], "timestamp_unix": time.time(),
            }
            if source is not None:
                record.update(status="ok", annotation=source["annotation"],
                              reused_from=source["path"], estimated_cost_cny=0.0,
                              input_tokens=0, output_tokens=0)
                reused += 1
            else:
                if historical_cost + spent >= settings["stop_cny"]:
                    print(f"达到全局费用停机线 ¥{settings['stop_cny']:.2f}，停止新请求")
                    break
                if args.max_cost_cny is not None and spent >= args.max_cost_cny:
                    print(f"达到本次费用上限 ¥{args.max_cost_cny:.2f}，停止新请求")
                    break
                attempted += 1
                try:
                    data_url = image_data_url(project_path(root, path), settings["max_image_side"])
                    response = client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ]}],
                        response_format={"type": "json_object"},
                        temperature=settings["temperature"],
                        max_tokens=settings["max_output_tokens"],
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
                    consecutive_errors = 0
                except Exception as exc:
                    record["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                    errors += 1
                    consecutive_errors += 1
                record["elapsed_seconds"] = round(time.time() - record["timestamp_unix"], 3)
            handles[split].write(json.dumps(record, ensure_ascii=False) + "\n")
            handles[split].flush()
            if record["status"] == "ok":
                known_by_path[path] = record
                known_by_hash[image["sha256"]] = record
            print(f"{split}/{image['image_id']} {record['status']} 本次¥{spent:.4f}", flush=True)
            if not warned and historical_cost + spent >= settings["warning_cny"]:
                print(f"警告：累计估算费用已达到 ¥{settings['warning_cny']:.2f}", flush=True)
                warned = True
            if consecutive_errors >= 3:
                print("连续 3 次失败，停止批量调用；检查错误记录后再续跑", flush=True)
                break
    finally:
        for handle in handles.values():
            handle.close()
    print(f"本次 API 请求 {attempted} 次，重复图片复用 {reused} 次，失败 {errors} 次，"
          f"新增估算费用 ¥{spent:.4f}，累计估算费用 ¥{historical_cost + spent:.4f}")
    return 1 if errors or consecutive_errors >= 3 else 0


if __name__ == "__main__":
    raise SystemExit(main())
