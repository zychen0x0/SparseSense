"""Download and extract official OpenMMLab nuImages 2D Detection + Semantic Segmentation
pretrained ResNet-50 + FPN weights (`htc_r50_fpn_coco-20e_20e_nuim`) for SparseSense.

Produces `ckpt/nuimages_htc_r50_fpn.pth` with keys mapped cleanly to:
  - `img_backbone.*` (ResNet-50 stages 1-4)
  - `img_neck.lateral_convs.{0..3}.*` & `img_neck.fpn_convs.{0..3}.*` (4-scale 256-d FPN)
"""

import argparse
import os
import urllib.request
import torch

NUIM_URLS = [
    "https://download.openmmlab.com/mmdetection3d/v0.1.0_models/nuimages_semseg/htc_r50_fpn_coco-20e_20e_nuim/htc_r50_fpn_coco-20e_20e_nuim_20201008_211415-d6c60a2c.pth",
    "https://download.openmmlab.com/mmdetection3d/v0.1.0_models/nuimages_semseg/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim/cascade_mask_rcnn_r50_fpn_coco-20e_20e_nuim_20201009_124951-40963960.pth",
]


def prepare_nuimages_r50_fpn(out_path: str = "ckpt/nuimages_htc_r50_fpn.pth") -> str:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 90 * 1024 * 1024:
        print(f"[nuImages Pretrain] Found existing valid checkpoint: {out_path}")
        return out_path

    raw_tmp = out_path + ".raw_download"
    downloaded = False
    for url in NUIM_URLS:
        try:
            print(f"[nuImages Pretrain] Downloading {url} ...", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=25) as resp, open(raw_tmp, "wb") as fout:
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    fout.write(chunk)
            if os.path.getsize(raw_tmp) > 100 * 1024 * 1024:
                downloaded = True
                break
        except Exception as exc:
            print(f"[nuImages Pretrain] Warning: failed from {url}: {exc}", flush=True)

    if not downloaded:
        raise RuntimeError("Failed to download nuImages ResNet50-FPN checkpoint from OpenMMLab CDN.")

    raw_ckpt = torch.load(raw_tmp, map_location="cpu", weights_only=False)
    src_sd = raw_ckpt.get("state_dict", raw_ckpt)
    mapped_sd = {}
    n_backbone, n_neck = 0, 0
    for k, v in src_sd.items():
        if k.startswith("backbone."):
            mapped_sd["img_" + k] = v
            n_backbone += 1
        elif k.startswith("neck.lateral_convs.") or k.startswith("neck.fpn_convs."):
            # Keep levels 0..3 matching SparseSense 4-level 256-channel FPN
            parts = k.split(".")
            lvl = int(parts[2])
            if 0 <= lvl < 4:
                mapped_sd["img_" + k] = v
                n_neck += 1

    assert n_backbone >= 100 and n_neck >= 16, (
        f"Unexpected key counts: backbone={n_backbone}, neck={n_neck}"
    )
    tmp_out = out_path + ".tmp"
    torch.save({"state_dict": mapped_sd, "meta": {"source": "nuImages_HTC_R50_FPN"}}, tmp_out)
    os.replace(tmp_out, out_path)
    if os.path.exists(raw_tmp):
        os.remove(raw_tmp)
    print(
        f"[nuImages Pretrain] Saved {out_path} ({n_backbone} img_backbone tensors + {n_neck} img_neck FPN tensors)!"
    )
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="ckpt/nuimages_htc_r50_fpn.pth")
    args = parser.parse_args()
    prepare_nuimages_r50_fpn(args.out)
