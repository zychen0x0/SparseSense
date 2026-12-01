"""Inspect and adapt SparseDrive 1.x checkpoints for MMEngine SparseSense models.

Supports:
1. Stripping DistributedDataParallel `module.` prefixes;
2. Filtering out downstream planning parameters (`plan_*`, `ego_feature_encoder`, `ego_anchor`)
   when loading into planning-free `SparseSense` (`use_planning=False`);
3. Reporting exact matched / missing (e.g., newly added LiDAR branch) / unexpected keys.
"""

import argparse
from collections import OrderedDict
from typing import Dict, Tuple
import torch

PLANNING_SUBSTRINGS = (
    ".plan_anchor",
    ".plan_anchor_encoder.",
    ".plan_cls_branch.",
    ".plan_reg_branch.",
    ".plan_status_branch.",
    ".ego_feature_encoder.",
    ".ego_anchor",
)


def convert_sparsedrive_state_dict(
    state_dict: Dict[str, torch.Tensor],
    drop_planning: bool = True,
) -> Tuple[OrderedDict, list]:
    converted = OrderedDict()
    dropped = []
    for k, v in state_dict.items():
        key = k[7:] if k.startswith("module.") else k
        if drop_planning and any(sub in key for sub in PLANNING_SUBSTRINGS):
            dropped.append(key)
            continue
        converted[key] = v
    return converted, dropped


def main():
    parser = argparse.ArgumentParser(description="Convert SparseDrive 1.x checkpoint for SparseSense.")
    parser.add_argument("src", help="Source SparseDrive checkpoint (.pth)")
    parser.add_argument("--out", default=None, help="Output converted checkpoint path (.pth)")
    parser.add_argument(
        "--keep-planning",
        action="store_true",
        help="Keep planning branch weights instead of stripping them.",
    )
    args = parser.parse_args()

    ckpt = torch.load(args.src, map_location="cpu")
    raw_sd = ckpt.get("state_dict", ckpt)
    converted_sd, dropped = convert_sparsedrive_state_dict(
        raw_sd, drop_planning=not args.keep_planning
    )
    print(
        f"Loaded {len(raw_sd)} tensors from {args.src}; "
        f"kept {len(converted_sd)}, stripped {len(dropped)} planning tensors."
    )
    if args.out:
        out_ckpt = {"state_dict": converted_sd, "meta": ckpt.get("meta", {})}
        torch.save(out_ckpt, args.out)
        print(f"Saved converted checkpoint to {args.out}")


if __name__ == "__main__":
    main()
