"""将已核定的中文 JSONL 标注转换为字符级训练样本。"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from captioning.annotation.batch import read_jsonl
from captioning.config import project_path


SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]
PAD, BOS, EOS, UNK = range(4)


def load_split_records(config: dict, root: Path, split: str) -> list[dict]:
    manifest = [row for row in read_jsonl(project_path(root, config["dataset"]["manifest_path"]))
                if row["split"] == split and row["status"] == "ok"]
    successful = {}
    for row in read_jsonl(project_path(root, config["annotation"][f"{split}_path"])):
        if row.get("status") == "ok":
            successful[row["path"]] = row
    missing = [image["path"] for image in manifest if image["path"] not in successful]
    if missing:
        raise ValueError(f"{split} 缺少 {len(missing)} 条有效标注，例如 {missing[:3]}")
    for image in manifest:
        if image["sha256"] != successful[image["path"]]["sha256"]:
            raise ValueError(f"图片哈希与标注不一致：{image['path']}")
    return [successful[image["path"]] for image in manifest]


def caption_fingerprint(records: list[dict], max_chars: int) -> str:
    digest = hashlib.sha256()
    digest.update(str(max_chars).encode("ascii"))
    for row in records:
        digest.update(row["path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(row["annotation"]["caption_zh"].encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def load_or_create_vocab(config: dict, root: Path, train_records: list[dict]) -> dict:
    max_chars = config["training"]["max_caption_chars"]
    fingerprint = caption_fingerprint(train_records, max_chars)
    path = project_path(root, config["training"]["vocab_path"])
    if path.exists():
        value = json.loads(path.read_text(encoding="utf-8"))
        if value["train_caption_sha256"] != fingerprint:
            raise ValueError(f"现有字表对应另一版训练标注：{path}")
        return value
    counts = Counter(char for row in train_records for char in row["annotation"]["caption_zh"][:max_chars])
    tokens = SPECIAL_TOKENS + [char for char, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
    value = {"tokens": tokens, "max_caption_chars": max_chars,
             "train_caption_sha256": fingerprint, "train_images": len(train_records)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return value


def encode_caption(caption: str, token_to_id: dict[str, int], max_chars: int) -> torch.Tensor:
    ids = [BOS] + [token_to_id.get(char, UNK) for char in caption[:max_chars]] + [EOS]
    return torch.tensor(ids, dtype=torch.long)


def decode_tokens(ids: list[int], tokens: list[str]) -> str:
    chars = []
    for token_id in ids:
        if token_id == EOS:
            break
        if token_id >= len(SPECIAL_TOKENS) and token_id < len(tokens):
            chars.append(tokens[token_id])
    return "".join(chars)


class FeatureCaptionDataset(Dataset):
    def __init__(self, records: list[dict], cache_path: Path, vocab: dict):
        cache = torch.load(cache_path, map_location="cpu", weights_only=True)
        expected_paths = [row["path"] for row in records]
        expected_hashes = [row["sha256"] for row in records]
        if cache["paths"] != expected_paths or cache["sha256"] != expected_hashes:
            raise ValueError(f"视觉特征缓存与标注清单不一致：{cache_path}")
        self.features = cache["features"]
        if len(self.features) != len(records):
            raise ValueError("视觉特征数量与标注数量不一致")
        self.records = records
        self.vocab = vocab
        token_to_id = {token: index for index, token in enumerate(vocab["tokens"])}
        self.captions = [encode_caption(row["annotation"]["caption_zh"], token_to_id,
                                        vocab["max_caption_chars"]) for row in records]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        return self.features[index], self.captions[index], self.records[index]["path"]


def collate_captions(batch: list[tuple]) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
    features, captions, paths = zip(*batch)
    return torch.stack(features), pad_sequence(captions, batch_first=True, padding_value=PAD), list(paths)
