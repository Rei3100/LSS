"""Release unused CUDA allocations after a model is discarded."""
from __future__ import annotations

import gc



def release_unused_vram() -> None:
    """推論モデルの参照を回収し、PyTorchの未使用CUDA予約領域をOS側へ返す。"""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
