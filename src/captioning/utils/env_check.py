"""检查 Python、Pillow、PyTorch 和 CUDA 是否可用。"""

from __future__ import annotations

import argparse
import json
import platform
import sys


def check_environment() -> dict:
    result: dict = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import PIL

        result["pillow"] = PIL.__version__
    except Exception as exc:
        result["pillow_error"] = f"{type(exc).__name__}: {exc}"

    try:
        import torch

        result["torch"] = torch.__version__
        result["torch_cuda_runtime"] = torch.version.cuda
        result["cuda_available"] = torch.cuda.is_available()
        cpu = torch.ones((2, 2)) @ torch.ones((2, 2))
        result["cpu_smoke_test"] = bool(torch.all(cpu == 2).item())
        if result["cuda_available"]:
            result["gpu_name"] = torch.cuda.get_device_name(0)
            gpu = torch.ones((2, 2), device="cuda") @ torch.ones((2, 2), device="cuda")
            result["gpu_smoke_test"] = bool(torch.all(gpu == 2).item())
        try:
            import torchvision

            result["torchvision"] = torchvision.__version__
        except Exception as exc:
            result["torchvision_error"] = f"{type(exc).__name__}: {exc}"
    except Exception as exc:
        result["torch_error"] = f"{type(exc).__name__}: {exc}"
        result["cuda_available"] = False
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="检查图像描述项目运行环境")
    parser.add_argument("--require-gpu", action="store_true", help="GPU 或 CUDA 计算不可用时返回错误码")
    args = parser.parse_args(argv)
    result = check_environment()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    core_ok = "pillow" in result and result.get("cpu_smoke_test") is True and "torchvision" in result
    gpu_ok = result.get("gpu_smoke_test") is True
    return 0 if core_ok and (not args.require_gpu or gpu_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
