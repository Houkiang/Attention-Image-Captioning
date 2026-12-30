"""下载课程跨域测试的 10 张开放油画与 10 张公开胸片。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "domain_shift"
MET_API = "https://collectionapi.metmuseum.org/public/collection/v1/objects/"
NLM_IMAGES = ("https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/"
              "Montgomery-County-CXR-Set/MontgomerySet/CXR_png/")
NLM_SOURCE = "https://lhncbc.nlm.nih.gov/CHRB/CHRB-resources.html"
PAINTINGS = {
    "landscape": (436575, 435809, 437299, 437326),
    "portrait": (437397, 436840, 435896),
    "still_life": (435882, 436528, 827660),
}
CHEST_XRAYS = (
    "MCUCXR_0021_0.png", "MCUCXR_0004_0.png", "MCUCXR_0049_0.png",
    "MCUCXR_0045_0.png", "MCUCXR_0042_0.png",
    "MCUCXR_0316_1.png", "MCUCXR_0142_1.png", "MCUCXR_0108_1.png",
    "MCUCXR_0354_1.png", "MCUCXR_0195_1.png",
)


def fetch(url: str, max_bytes: int = 25_000_000) -> bytes:
    request = Request(url, headers={"User-Agent": "NLP-final-course-project/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                content = response.read(max_bytes + 1)
            if not content or len(content) > max_bytes:
                raise ValueError(f"文件为空或超过 {max_bytes} 字节：{url}")
            return content
        except (HTTPError, URLError, TimeoutError) as error:
            if attempt == 2:
                raise RuntimeError(f"下载失败：{url}") from error
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def image_info(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        return image.size


def save_image(url: str, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        content = fetch(url)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_bytes(content)
        try:
            image_info(temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    width, height = image_info(path)
    content = path.read_bytes()
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "source_image_url": url,
        "sha256": hashlib.sha256(content).hexdigest(),
        "bytes": len(content),
        "width": width,
        "height": height,
    }


def painting_jobs() -> list[dict]:
    jobs = []
    for genre, object_ids in PAINTINGS.items():
        for object_id in object_ids:
            metadata_url = MET_API + str(object_id)
            metadata = json.loads(fetch(metadata_url, max_bytes=1_000_000))
            if metadata["objectID"] != object_id or not metadata["isPublicDomain"]:
                raise ValueError(f"作品未确认开放获取：{object_id}")
            if "oil" not in metadata["medium"].lower() or not metadata["primaryImageSmall"]:
                raise ValueError(f"作品不符合油画图像条件：{object_id}")
            jobs.append({
                "domain": "oil_painting",
                "genre": genre,
                "source_page": metadata["objectURL"],
                "source_metadata_url": metadata_url,
                "source_license": "The Met Open Access / CC0",
                "object_id": object_id,
                "title": metadata["title"],
                "artist": metadata["artistDisplayName"],
                "date": metadata["objectDate"],
                "medium": metadata["medium"],
                "image_url": metadata["primaryImageSmall"],
                "target": OUTPUT / "oil_painting" / f"met_{object_id}.jpg",
            })
    return jobs


def chest_jobs() -> list[dict]:
    jobs = []
    for filename in CHEST_XRAYS:
        label = int(filename.removesuffix(".png").rsplit("_", 1)[1])
        jobs.append({
            "domain": "chest_xray",
            "source_page": NLM_SOURCE,
            "source_license": "NLM Montgomery County CXR public research dataset; see source terms",
            "source_dataset": "Montgomery County CXR Set",
            "source_label": "normal" if label == 0 else "TB-consistent abnormal findings",
            "source_label_code": label,
            "image_url": NLM_IMAGES + filename,
            "target": OUTPUT / "chest_xray" / filename,
        })
    return jobs


def download_job(job: dict) -> dict:
    details = save_image(job["image_url"], job["target"])
    record = {key: value for key, value in job.items() if key not in ("target", "image_url")}
    record.update(details)
    return record


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    jobs = painting_jobs() + chest_jobs()
    if len(jobs) != 20:
        raise AssertionError("预期 20 张图片")
    records = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {executor.submit(download_job, job): job for job in jobs}
        for future in as_completed(futures):
            record = future.result()
            records.append(record)
            print(f"已校验 {len(records)}/20：{record['path']}", flush=True)
    records.sort(key=lambda record: (record["domain"], record["path"]))
    manifest = OUTPUT / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
                        encoding="utf-8")
    summary = {
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "oil_painting_count": sum(record["domain"] == "oil_painting" for record in records),
        "chest_xray_count": sum(record["domain"] == "chest_xray" for record in records),
        "chest_source_label_counts": {
            "normal": sum(record.get("source_label_code") == 0 for record in records),
            "TB-consistent abnormal findings": sum(record.get("source_label_code") == 1 for record in records),
        },
        "total_bytes": sum(record["bytes"] for record in records),
    }
    (OUTPUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    print(f"完成：{manifest}；共 {summary['total_bytes'] / 1_000_000:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
