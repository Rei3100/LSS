from pathlib import Path


def resource_root() -> Path:
    return Path(__file__).resolve().parent.parent
