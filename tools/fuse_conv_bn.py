import argparse
import torch
from mmcv.cnn import fuse_conv_bn
from mmengine.config import Config
from mmengine.runner import load_checkpoint, save_checkpoint
import projects.mmdet3d_plugin  # noqa: F401
from mmdet3d.registry import MODELS


def parse_args():
    parser = argparse.ArgumentParser(description="Fuse Conv and BN layers in a checkpoint")
    parser.add_argument("config", help="model config file path")
    parser.add_argument("checkpoint", help="source checkpoint path")
    parser.add_argument("out", help="output fused checkpoint path")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, args.checkpoint, map_location="cpu")
    fused_model = fuse_conv_bn(model)
    save_checkpoint(fused_model.state_dict(), args.out)


if __name__ == "__main__":
    main()
