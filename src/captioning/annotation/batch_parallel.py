"""有限并发的全量中文标注；主线程负责费用、去重和逐条落盘。"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import hashlib
import json
import os
from pathlib import Path
import threading
import time

from openai import OpenAI

from captioning.annotation.batch import read_jsonl
from captioning.annotation.pilot import RATES_CNY_PER_MILLION, image_data_url, validate_annotation
from captioning.config import DEFAULT_CONFIG, load_config, project_path


_worker_state = threading.local()


def _call(image: dict, *, root: Path, settings: dict, prompt: str, prompt_id: str,
          prompt_hash: str, model: str, seed: int, api_key: str) -> dict:
    record = {
        "status": "error", "split": image["split"], "image_id": image["image_id"],
        "path": image["path"], "sha256": image["sha256"], "prompt_id": prompt_id,
        "prompt_sha256": prompt_hash, "model_requested": model,
        "temperature": settings["temperature"], "seed": seed,
        "max_image_side": settings["max_image_side"], "timestamp_unix": time.time(),
    }
    try:
        client = getattr(_worker_state, "client", None)
        if client is None:
            client = OpenAI(api_key=api_key, base_url=settings["base_url"], timeout=90.0, max_retries=2)
            _worker_state.client = client
        data_url = image_data_url(project_path(root, image["path"]), settings["max_image_side"])
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ]}],
            response_format={"type": "json_object"},
            temperature=settings["temperature"],
            max_tokens=settings["max_output_tokens"],
            seed=seed,
            extra_body={"enable_thinking": False},
        )
        raw = response.choices[0].message.content or ""
        usage = response.usage
        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        input_rate, output_rate = RATES_CNY_PER_MILLION[model]
        cost = (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000
        record.update(model_returned=response.model, request_id=response.id,
                      finish_reason=response.choices[0].finish_reason,
                      input_tokens=input_tokens, output_tokens=output_tokens,
                      estimated_cost_cny=cost, raw_response=raw)
        record["annotation"] = validate_annotation(raw)
        record["status"] = "ok"
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    record["elapsed_seconds"] = round(time.time() - record["timestamp_unix"], 3)
    return record


def _reuse(image: dict, source: dict, prompt_id: str, prompt_hash: str, model: str,
           settings: dict, seed: int) -> dict:
    return {
        "status": "ok", "split": image["split"], "image_id": image["image_id"],
        "path": image["path"], "sha256": image["sha256"], "prompt_id": prompt_id,
        "prompt_sha256": prompt_hash, "model_requested": model,
        "temperature": settings["temperature"], "seed": seed,
        "max_image_side": settings["max_image_side"], "timestamp_unix": time.time(),
        "annotation": source["annotation"], "reused_from": source["path"],
        "input_tokens": 0, "output_tokens": 0, "estimated_cost_cny": 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="有限并发的 Train/Val 中文图片标注")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--split", choices=("train", "val", "all"), default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-cost-cny", type=float, help="本次运行的新增费用上限")
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= 16:
        parser.error("--workers 必须在 1–16 之间")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit 必须大于零")
    if args.max_cost_cny is not None and args.max_cost_cny <= 0:
        parser.error("--max-cost-cny 必须大于零")
    api_key = os.getenv("DASHSCOPE_API_KEY")
    if not api_key:
        parser.error("缺少 DASHSCOPE_API_KEY 环境变量")

    config, root = load_config(args.config)
    settings = config["annotation"]
    prompt_id = settings["full_prompt"]
    model = settings["full_model"]
    prompt = (root / "prompts" / f"{prompt_id}.txt").read_text(encoding="utf-8").strip()
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    splits = ("train", "val") if args.split == "all" else (args.split,)
    outputs = {split: project_path(root, settings[f"{split}_path"]) for split in splits}
    previous = {split: read_jsonl(path) for split, path in outputs.items()}
    for split, rows in previous.items():
        for row in rows:
            if (row.get("status") == "ok" and row.get("annotation_source") != "manual_visual_review"
                    and (row.get("prompt_sha256"), row.get("model_requested")) != (prompt_hash, model)):
                parser.error(f"{outputs[split]} 中已有不同提示词或模型的标注")
    known_paths = {row["path"]: row for rows in previous.values() for row in rows if row.get("status") == "ok"}
    known_hashes = {row["sha256"]: row for rows in previous.values() for row in rows if row.get("status") == "ok"}
    manifest = read_jsonl(project_path(root, config["dataset"]["manifest_path"]))
    images = [row for row in manifest if row["split"] in splits and row["status"] == "ok"]
    if args.limit is not None:
        images = images[:args.limit]
    ledger_paths = {project_path(root, settings[name]) for name in ("pilot_path", "train_path", "val_path")}
    historical_cost = sum(row.get("estimated_cost_cny", 0) for path in ledger_paths for row in read_jsonl(path))
    if historical_cost >= settings["stop_cny"]:
        parser.error(f"累计费用 ¥{historical_cost:.2f} 已达停机线")

    for path in outputs.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    handles = {split: path.open("a", encoding="utf-8", newline="\n") for split, path in outputs.items()}
    written = 0
    reused = 0
    attempted = 0
    errors = 0
    spent = 0.0
    consecutive_errors = 0
    warned = historical_cost >= settings["warning_cny"]
    stopped = False

    def save(record: dict) -> None:
        nonlocal written, reused
        handles[record["split"]].write(json.dumps(record, ensure_ascii=False) + "\n")
        handles[record["split"]].flush()
        written += 1
        if record["status"] == "ok":
            known_paths[record["path"]] = record
            known_hashes[record["sha256"]] = record
        if "reused_from" in record:
            reused += 1
        if written % 25 == 0 or record["status"] == "error":
            print(f"已写入 {written} 条，本次费用 ¥{spent:.4f}，最近：{record['path']} {record['status']}", flush=True)

    try:
        groups: OrderedDict[str, list[dict]] = OrderedDict()
        for image in images:
            old = known_paths.get(image["path"])
            if old is not None:
                if old["sha256"] != image["sha256"]:
                    raise ValueError(f"图片内容已变化：{image['path']}")
                continue
            source = known_hashes.get(image["sha256"])
            if source is not None:
                save(_reuse(image, source, prompt_id, prompt_hash, model, settings, config["project"]["seed"]))
            else:
                groups.setdefault(image["sha256"], []).append(image)
        pending: dict[Future, list[dict]] = {}
        iterator = iter(groups.values())
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            while True:
                while len(pending) < args.workers and not stopped:
                    if historical_cost + spent >= settings["stop_cny"] or (
                        args.max_cost_cny is not None and spent >= args.max_cost_cny
                    ):
                        stopped = True
                        break
                    group = next(iterator, None)
                    if group is None:
                        break
                    future = pool.submit(_call, group[0], root=root, settings=settings,
                                         prompt=prompt, prompt_id=prompt_id, prompt_hash=prompt_hash,
                                         model=model, seed=config["project"]["seed"], api_key=api_key)
                    pending[future] = group
                    attempted += 1
                if not pending:
                    break
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    group = pending.pop(future)
                    record = future.result()
                    spent += record.get("estimated_cost_cny", 0)
                    save(record)
                    if record["status"] == "ok":
                        consecutive_errors = 0
                        for duplicate in group[1:]:
                            save(_reuse(duplicate, record, prompt_id, prompt_hash, model,
                                        settings, config["project"]["seed"]))
                    else:
                        errors += 1
                        consecutive_errors += 1
                    if not warned and historical_cost + spent >= settings["warning_cny"]:
                        print(f"警告：累计估算费用已达到 ¥{settings['warning_cny']:.2f}", flush=True)
                        warned = True
                    if consecutive_errors >= 3:
                        stopped = True
                if stopped and not pending:
                    break
    finally:
        for handle in handles.values():
            handle.close()
    print(f"本次 API 请求 {attempted} 次，写入 {written} 条，复用 {reused} 张，失败 {errors} 次，"
          f"新增费用 ¥{spent:.4f}，累计费用 ¥{historical_cost + spent:.4f}")
    if stopped:
        print("批量处理提前停止；检查费用或连续错误后可重新运行以续跑")
    return 1 if errors or stopped else 0


if __name__ == "__main__":
    raise SystemExit(main())
