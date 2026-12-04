"""Test and evaluate SparseSense / SparseDrive with the MMEngine Runner."""

import argparse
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
import mmengine
from mmengine.config import Config, DictAction
from mmengine.runner import Runner

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def parse_args():
    parser = argparse.ArgumentParser(description="Test SparseSense with MMEngine Runner")
    parser.add_argument("config", help="test config file path")
    parser.add_argument("checkpoint", nargs="?", default=None, help="checkpoint file")
    parser.add_argument("--work-dir", help="directory to save evaluation logs and metrics")
    parser.add_argument("--out", help="optional path to dump raw predictions (.pkl)")
    parser.add_argument(
        "--result-file",
        "--result_file",
        dest="result_file",
        default=None,
        help="evaluate precomputed results (.pkl) directly without running model inference",
    )
    parser.add_argument("--format-only", action="store_true")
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
    mmengine.mkdir_or_exist(osp.abspath(cfg.work_dir))

    if args.result_file is not None:
        import projects.mmdet3d_plugin  # noqa: F401
        from mmdet3d.registry import DATASETS

        outputs = mmengine.load(args.result_file)
        ds_cfg = dict(cfg.test_dataloader.dataset)
        ds_cfg["work_dir"] = cfg.work_dir
        dataset = DATASETS.build(ds_cfg)
        if args.format_only:
            dataset.format_results(outputs, jsonfile_prefix=cfg.work_dir)
        else:
            metrics = dataset.evaluate(outputs, eval_mode=cfg.eval_mode)
            print(metrics)
        return

    assert args.checkpoint is not None, "Please provide `checkpoint` or `--result-file`."
    cfg.load_from = args.checkpoint
    if cfg.get("test_evaluator") is not None and isinstance(cfg.test_evaluator, dict):
        cfg.test_evaluator.setdefault("work_dir", cfg.work_dir)

    runner = Runner.from_cfg(cfg)
    if args.out is not None:
        from mmengine.hooks import Hook

        class _SavePredHook(Hook):
            def __init__(self, out_path):
                self.out_path = out_path
                self.preds = []

            def after_test_iter(self, runner, batch_idx, data_batch=None, outputs=None):
                if outputs:
                    self.preds.extend(outputs)

            def after_test(self, runner):
                if runner.rank == 0:
                    mmengine.dump(self.preds, self.out_path)

        runner.register_hook(_SavePredHook(args.out))

    runner.test()


if __name__ == "__main__":
    torch.multiprocessing.set_start_method("fork", force=True)
    main()
