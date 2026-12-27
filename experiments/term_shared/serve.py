"""Launch exactly one owner of a resident Ascend engine per socket."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess as sp
import sys
import time

from experiments.term_v3 import run as v3
from experiments.term_v6.worker import idle_chips
from .hub import serve

v2 = v3.v2


def environment(name, chips, profile):
    root = Path(".local/engine-cache") / name / f"p12-{profile}"
    root.mkdir(exist_ok=True, parents=True)
    if len(chips) > 1:
        os.environ.update(v3.network())
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, chips)),
        VLLM_WORKER_MULTIPROC_METHOD="spawn", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1", VLLM_USE_MODELSCOPE="false", VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false", VLLM_CACHE_ROOT=str((root/"vllm").resolve()),
        TRITON_CACHE_DIR=str((root/"triton").resolve()), VLLM_LOGGING_LEVEL="INFO",
        VLLM_DISABLE_COMPILE_CACHE="0", VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS="30")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=v2.MODELS5)
    parser.add_argument("--devices", required=True, help="comma-separated logical Ascend devices")
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--profile", choices=["reference", "prefix", "sync", "invariant", "offline"],
                        default="reference")
    parser.add_argument("--policy", choices=["intact", "dynamic"], default="intact",
                        help="preserve logical batches or allow interleaving within engine steps")
    parser.add_argument("--bench", action="store_true", help="allow isolated blocking tests and cache resets")
    parser.add_argument("--idle", type=int, default=1800, help="exit after this many seconds without work")
    a = parser.parse_args()
    if not __debug__ or a.idle < 1:
        parser.error("Require assertions and a positive idle timeout")
    chips = [int(x) for x in a.devices.split(",")]
    cfg = v2.config(a.model)
    if len(chips) != cfg["tensor_parallel_size"] or len(set(i//2 for i in chips)) != len(chips):
        parser.error("Wrong chip allocation")
    if a.profile == "prefix":
        cfg.update(enable_prefix_caching=True, max_num_batched_tokens=4096)
    if a.profile == "sync":
        cfg.update(async_scheduling=False)
    if a.policy == "intact" and a.profile not in ("reference", "sync", "offline"):
        parser.error("Use reference, sync or offline for intact batches")
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0" if a.profile == "offline" else "1"
    os.environ["VLLM_BATCH_INVARIANT"] = "1" if a.profile == "invariant" else "0"
    folder = Path(os.environ["LA_MODELS"]) / a.model
    manifest = v2.raw_hash(folder/"download.manifest.json")
    if (folder/"VERIFIED").read_text().strip() != manifest:
        raise ValueError("Unverified model")
    a.socket.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    if a.socket.exists():
        raise FileExistsError(a.socket)
    locks = []
    for chip in sorted(chips):
        lock = Path(f".local/p12-chip-{chip}.lock").open("a")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locks.append(lock)
    if not set(chips) <= idle_chips(sp.check_output(["npu-smi", "info"], text=True, timeout=30)):
        raise ValueError("Chips already in use")
    environment(a.model, chips, a.profile)
    start = time.monotonic()
    from vllm import LLM
    print("loading", a.model, chips, cfg, flush=True)
    llm = LLM(model=str(folder), **cfg)
    try:
        runtime = v3.runtime(llm, {"engine": cfg})
        conf = llm.llm_engine.vllm_config
        client = type(llm.llm_engine.engine_core).__name__
        if a.profile == "offline" and "Inproc" not in client:
            raise ValueError(f"Expected an in-process engine, got {client}")
        if a.profile == "sync" and conf.scheduler_config.async_scheduling:
            raise ValueError("Synchronous scheduling was not enabled")
        if bool(conf.cache_config.enable_prefix_caching) != cfg["enable_prefix_caching"]:
            raise ValueError("Unexpected prefix cache configuration")
        from importlib.metadata import version
        info = dict(model=a.model, devices=chips, profile=a.profile, manifest=manifest, policy=a.policy,
                    engine=cfg, runtime=runtime, bench=a.bench,
                    async_scheduling=conf.scheduler_config.async_scheduling, client=client,
                    packages={p: version(p) for p in ("vllm", "vllm-ascend", "xgrammar", "transformers")},
                    code={p.name: v2.raw_hash(p) for p in (Path(__file__), Path(__file__).with_name("hub.py"))})
        print("ready", round(time.monotonic()-start, 3), info, flush=True)
        serve(a.socket, llm, info, a.idle)
    finally:
        llm.llm_engine.engine_core.shutdown(timeout=30)


if __name__ == "__main__" and sys.argv[1:2] == [v2.GEMMA]:
    os.environ["LA_GEMMA_BF16"] = "1"
if __name__ in ("__main__", "__mp_main__") and os.environ.get("LA_GEMMA_BF16") == "1":
    from experiments.ascend_gemma import GemmaFinder, MODULE, ATTN
    if MODULE in sys.modules or ATTN in sys.modules:
        raise RuntimeError("Install Gemma guard before Ascend")
    sys.meta_path.insert(0, GemmaFinder())

if __name__ == "__main__":
    main()
