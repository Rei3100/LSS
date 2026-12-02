from pathlib import Path

from scripts import devmem, gpu_lease

ROOT = Path(__file__).resolve().parents[1]


def test_development_and_product_take_the_same_device_lock():
    # The product worker keeps its own copy; the shared name keeps the two exclusive.
    worker = (ROOT / "workers/separation/an_separation/gpu_lease.py").read_text(encoding="utf-8")
    assert 'f"Local\\\\LSS-CUDA-Device-{device_index}-v1"' in worker
    assert gpu_lease.MUTEX_NAME.format(index=0) == "Local\\LSS-CUDA-Device-0-v1" == devmem.LEASE_NAME


def test_common_scripts_do_not_import_product_code():
    for path in (ROOT / "scripts").rglob("*.py"):
        assert "workers.separation" not in path.read_text(encoding="utf-8"), path.name
