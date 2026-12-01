"""モデル設定YAMLの安全な読み込みと、壊れたキャッシュの1回限りの自己修復。"""
from __future__ import annotations

from pathlib import Path

import yaml


class ModelConfigLoader(yaml.SafeLoader):
    """MSST設定で使われるtupleだけをSafeLoaderへ追加する。"""


def _construct_python_tuple(loader: ModelConfigLoader, node: yaml.SequenceNode) -> tuple:
    return tuple(loader.construct_sequence(node))


ModelConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple", _construct_python_tuple)


def load_model_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        config = yaml.load(stream, Loader=ModelConfigLoader)
    if not isinstance(config, dict):
        raise ValueError(f"モデル設定のルートがオブジェクトではありません: {path}")
    return config
