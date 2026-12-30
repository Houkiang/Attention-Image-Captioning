"""读取项目 TOML 配置并将相对路径解析到项目根目录。"""

from pathlib import Path
import tomllib


DEFAULT_CONFIG = Path("configs/project.toml")


def load_config(path: str | Path = DEFAULT_CONFIG) -> tuple[dict, Path]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("rb") as handle:
        config = tomllib.load(handle)
    return config, config_path.parent.parent


def project_path(root: Path, value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path
