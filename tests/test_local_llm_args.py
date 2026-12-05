from pathlib import Path

from scripts import local_llm


def model(args=()):
    return local_llm.Model(name="m", path=Path("m.gguf"), size_bytes=1, kind="chat", ctx=4096, args=args,
                           ram_gb=1.0, request={}, notes="", sha256="0" * 64, vram_gib=1)


def test_gpu_model_reads_its_file_without_mapping_so_the_job_accounts_for_it():
    args = local_llm.server_args(model(), 1, Path("m.gguf"), None)
    assert args[args.index("--load-mode") + 1] == "none"


def test_partly_offloaded_and_cpu_models_keep_the_mapped_file():
    assert "--load-mode" not in local_llm.server_args(model(("--n-cpu-moe", "6")), 1, Path("m.gguf"), None)
    assert "--load-mode" not in local_llm.server_args(model(), 1, Path("m.gguf"), None, cpu=True)
