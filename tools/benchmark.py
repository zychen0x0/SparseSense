import argparse
import time
import torch
from mmengine.config import Config
from mmengine.runner import Runner, load_checkpoint
import projects.mmdet3d_plugin  # noqa: F401
from mmdet3d.registry import MODELS


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark SparseSense inference throughput (FPS)")
    parser.add_argument("config", help="test config file path")
    parser.add_argument("checkpoint", nargs="?", default=None, help="optional checkpoint")
    parser.add_argument("--samples", default=200, type=int, help="number of samples to benchmark")
    parser.add_argument("--log-interval", default=50, type=int)
    parser.add_argument("--amp", action="store_true", help="enable FP16 autocast")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    data_loader = Runner.build_dataloader(cfg.test_dataloader)
    model = MODELS.build(cfg.model)
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint, map_location="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    num_warmup = 5
    pure_inf_time = 0.0
    measured = 0
    with torch.no_grad():
        for i, data in enumerate(data_loader):
            if device.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.perf_counter()
            with torch.cuda.amp.autocast(enabled=args.amp and device.type == "cuda"):
                model.test_step(data)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_time

            if i >= num_warmup:
                pure_inf_time += elapsed
                measured += 1
                if (i + 1) % args.log_interval == 0:
                    fps = measured / pure_inf_time
                    print(f"Done [{i + 1}/{args.samples}], fps: {fps:.2f} sample/s")
            if (i + 1) >= args.samples:
                break

    if measured > 0:
        print(f"Overall fps: {measured / pure_inf_time:.2f} sample/s")


if __name__ == "__main__":
    main()
