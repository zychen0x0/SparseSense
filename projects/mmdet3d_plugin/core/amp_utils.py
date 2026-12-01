from functools import wraps
from inspect import signature
import torch
import torch.distributed as dist


def _cast_fp32(obj):
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() and obj.dtype in (torch.float16, torch.bfloat16):
            return obj.float()
        return obj
    if isinstance(obj, dict):
        return {k: _cast_fp32(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cast_fp32(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cast_fp32(v) for v in obj)
    return obj


def force_fp32(apply_to=None, out_fp16=False):
    if isinstance(apply_to, str):
        apply_to = (apply_to,)

    def decorator(fn):
        sig = signature(fn)
        param_names = list(sig.parameters.keys())

        @wraps(fn)
        def wrapper(*args, **kwargs):
            new_args = list(args)
            new_kwargs = dict(kwargs)
            if apply_to is None:
                new_args = [_cast_fp32(a) for a in new_args]
                new_kwargs = {k: _cast_fp32(v) for k, v in new_kwargs.items()}
            else:
                for idx, name in enumerate(param_names):
                    if name in apply_to:
                        if idx < len(new_args):
                            new_args[idx] = _cast_fp32(new_args[idx])
                        elif name in new_kwargs:
                            new_kwargs[name] = _cast_fp32(new_kwargs[name])
            with torch.cuda.amp.autocast(enabled=False):
                out = fn(*new_args, **new_kwargs)
            return out

        return wrapper

    return decorator


def auto_fp16(apply_to=None, out_fp32=False):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            out = fn(*args, **kwargs)
            if out_fp32:
                out = _cast_fp32(out)
            return out

        return wrapper

    return decorator


def reduce_mean(tensor: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized()):
        return tensor
    tensor = tensor.clone()
    dist.all_reduce(tensor.div_(dist.get_world_size()), op=dist.ReduceOp.SUM)
    return tensor
