"""Train SparseSense / SparseDrive with the MMEngine Runner."""

import argparse
import glob
import os
import os.path as osp
import resource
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
from mmengine.config import Config, DictAction
from mmengine.runner import Runner

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def parse_args():
    parser = argparse.ArgumentParser(description="Train SparseSense with MMEngine Runner")
    parser.add_argument("config", help="train config file path")
    parser.add_argument("--work-dir", help="the dir to save logs and checkpoints")
    parser.add_argument(
        "--resume",
        nargs="?",
        type=str,
        const="auto",
        help="If checkpoint path is specified, resume from it; if unspecified, auto-resume from latest.",
    )
    parser.add_argument("--resume-from", default=None, help="legacy alias for --resume <ckpt>")
    parser.add_argument("--load-from", default=None, help="warm-start weights path")
    parser.add_argument(
        "--no-validate",
        action="store_true",
        help="disable validation loop during training",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument(
        "--cfg-options",
        nargs="+",
        action=DictAction,
        help="override config settings in xxx=yyy format",
    )
    parser.add_argument(
        "--launcher",
        choices=["none", "pytorch", "slurm", "mpi"],
        default="none",
        help="job launcher",
    )
    parser.add_argument("--local_rank", "--local-rank", type=int, default=0)
    args = parser.parse_args()
    if "LOCAL_RANK" not in os.environ:
        os.environ["LOCAL_RANK"] = str(args.local_rank)
    return args


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get("work_dir", None) is None:
        cfg.work_dir = osp.join(
            "./work_dirs", osp.splitext(osp.basename(args.config))[0]
        )

    if args.load_from is not None:
        cfg.load_from = args.load_from
    elif isinstance(cfg.get("load_from"), str) and "*" in cfg.load_from:
        cands = sorted(glob.glob(cfg.load_from))
        cfg.load_from = cands[-1] if cands else osp.join(osp.dirname(cfg.load_from), "epoch_6.pth")

    if args.resume_from is not None:
        cfg.resume = True
        cfg.load_from = args.resume_from
    elif args.resume == "auto":
        cfg.resume = True
        cfg.load_from = None
    elif args.resume is not None:
        cfg.resume = True
        cfg.load_from = args.resume

    if args.no_validate:
        cfg.val_cfg = None
        cfg.val_dataloader = None
        cfg.val_evaluator = None

    if cfg.get("val_evaluator") is not None and isinstance(cfg.val_evaluator, dict):
        cfg.val_evaluator.setdefault("work_dir", cfg.work_dir)

    cfg.randomness = dict(seed=args.seed, deterministic=args.deterministic)

    runner = Runner.from_cfg(cfg)
    runner.train()


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork", force=True)
    main()
