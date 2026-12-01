from mmdet3d.registry import DATA_SAMPLERS as SAMPLER
from mmengine.registry import build_from_cfg

__all__ = ["SAMPLER", "build_sampler"]


def build_sampler(cfg, default_args=None):
    return build_from_cfg(cfg, SAMPLER, default_args=default_args)
