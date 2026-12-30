"""单参考中文 caption 的语料级字级和 jieba 词级 BLEU。"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path

import jieba


def ngrams(tokens: list[str], size: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[index:index + size]) for index in range(len(tokens) - size + 1))


def corpus_bleu(pairs: list[tuple[list[str], list[str]]], max_order: int) -> float:
    numerators = [0] * max_order
    denominators = [0] * max_order
    prediction_length = 0
    reference_length = 0
    for prediction, reference in pairs:
        prediction_length += len(prediction)
        reference_length += len(reference)
        for order in range(1, max_order + 1):
            predicted = ngrams(prediction, order)
            expected = ngrams(reference, order)
            numerators[order - 1] += sum(min(count, expected[gram]) for gram, count in predicted.items())
            denominators[order - 1] += sum(predicted.values())
    if prediction_length == 0 or any(value == 0 for value in numerators):
        return 0.0
    precision_log = sum(math.log(numerator / denominator)
                        for numerator, denominator in zip(numerators, denominators)) / max_order
    brevity_penalty = min(1.0, math.exp(1 - reference_length / prediction_length))
    return brevity_penalty * math.exp(precision_log)


def tokenized_pairs(rows: list[dict], tokenizer: str) -> list[tuple[list[str], list[str]]]:
    if tokenizer == "char":
        return [(list(row["prediction"].replace(" ", "")), list(row["reference"].replace(" ", "")))
                for row in rows]
    return [(jieba.lcut(row["prediction"].strip()), jieba.lcut(row["reference"].strip())) for row in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="计算单参考中文 BLEU-1/BLEU-4")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    rows = [json.loads(line) for line in args.predictions.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        parser.error("预测文件为空")
    result = {"images": len(rows), "reference_type": "multimodal_model_pseudo_reference"}
    for tokenizer in ("char", "jieba"):
        pairs = tokenized_pairs(rows, tokenizer)
        result[f"bleu1_{tokenizer}"] = round(corpus_bleu(pairs, 1), 6)
        result[f"bleu4_{tokenizer}"] = round(corpus_bleu(pairs, 4), 6)
    result["mean_prediction_chars"] = round(sum(len(row["prediction"]) for row in rows) / len(rows), 2)
    result["empty_predictions"] = sum(not row["prediction"].strip() for row in rows)
    result["repeated_char_trigram_images"] = sum(
        len(ngrams(list(row["prediction"]), 3)) < max(len(row["prediction"]) - 2, 0)
        for row in rows
    )
    output = args.output or args.predictions.with_suffix(".metrics.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"结果：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
