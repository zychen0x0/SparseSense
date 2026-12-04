"""Real-dataloader training throughput benchmark for SparseSense (no cached batch).

Reports steady-state seconds/iter, data-wait seconds/iter, samples/s and peak VRAM.

Example:
    PYTHONPATH=. python tools/bench_train_speed.py projects/configs/sparsesense_av2_3d_stage1_pro6000.py \
        --ann data/infos/av2/av2_infos_mini_train.pkl --bs 16 --iters 200 --warmup 30
"""

import argparse
import json
import os
import resource
import time
import cv2

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
cv2.setNumThreads(0)
try:
    _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65535, _hard), _hard))
except Exception:
    pass

import torch
torch.multiprocessing.set_sharing_strategy("file_system")
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import Runner

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--ann", default=None)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--with-cp", action="store_true")
    ap.add_argument("--out", default="work_dirs/bench_train_speed.json")
    args = ap.parse_args()

    init_default_scope("mmdet3d")
    import mmdet.models  # noqa: F401
    import projects.mmdet3d_plugin  # noqa: F401
    from mmdet3d.registry import MODELS

    cfg = Config.fromfile(args.config)
    dl_cfg = cfg.train_dataloader
    dl_cfg.batch_size = args.bs
    if args.workers is not None:
        dl_cfg.num_workers = args.workers
    if args.ann:
        dl_cfg.dataset.ann_file = args.ann
    if args.data_root:
        dl_cfg.dataset.data_root = args.data_root
    if args.no_compile:
        cfg.model.head.det_head.compile_decoder_mlp = False
        cfg.model.head.map_head.compile_decoder_mlp = False
    if args.with_cp:
        cfg.model.img_backbone.with_cp = True

    loader = Runner.build_dataloader(dl_cfg, seed=0)
    model = MODELS.build(cfg.model).cuda()
    model.init_weights()
    model.train()
    from mmengine.optim import build_optim_wrapper
    optim = build_optim_wrapper(model, cfg.optim_wrapper)

    torch.cuda.reset_peak_memory_stats()
    it = iter(loader)
    step_t, data_t = [], []
    total = args.warmup + args.iters
    t_end = time.perf_counter()
    for i in range(total):
        t0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        t1 = time.perf_counter()
        log_vars = model.train_step(batch, optim)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        if i >= args.warmup:
            data_t.append(t1 - t_end)
            step_t.append(t2 - t_end)
        t_end = t2
        if i % 20 == 0:
            loss = float(log_vars.get("loss", float("nan")))
            print(f"[iter {i:4d}] step={t2 - t0:.3f}s data={t1 - t0:.3f}s loss={loss:.3f}", flush=True)

    n = len(step_t)
    res = {
        "config": args.config,
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": args.bs,
        "num_workers": dl_cfg.num_workers,
        "compile": not args.no_compile,
        "with_cp": args.with_cp,
        "iters_measured": n,
        "sec_per_iter": sum(step_t) / n,
        "data_wait_per_iter": sum(data_t) / n,
        "samples_per_sec": args.bs * n / sum(step_t),
        "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "cpu_count": os.cpu_count(),
    }
    print("BENCH_RESULT " + json.dumps(res), flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork", force=True)
    main()
