"""Scoped inference settings for a declared compute-node sampling operation.

Importing this module does not import Torch or probe a GPU. cuDNN settings are
process-global, so callers must use the context in their isolated sampler child,
not across concurrent threads that alter the same Torch backend settings.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from typing import Any, Iterator


@contextmanager
def inference_context(*, disable_cudnn: bool = False,
                      inference_dtype: str = "float32") -> Iterator[dict[str, Any]]:
    """Resolve declared precision/cuDNN settings and restore backend state.

    cuDNN is enabled by default, including when an earlier context disabled it.
    An explicit disable remains available; the prior backend state is restored.
    Float32 preserves the existing sampler's precision behavior. Explicit BF16
    uses CUDA autocast and fails before sampling if CUDA is unavailable. This
    helper changes neither model parameters nor the sampler's RNG/gradient mode.
    """
    if type(disable_cudnn) is not bool:
        raise ValueError("disable_cudnn must be a boolean")
    if inference_dtype not in ("float32", "bfloat16"):
        raise ValueError("inference_dtype must be float32 or bfloat16")

    import torch

    previous_cudnn = torch.backends.cudnn.enabled
    try:
        torch.backends.cudnn.enabled = not disable_cudnn
        if inference_dtype == "bfloat16":
            if not torch.cuda.is_available():
                raise RuntimeError("bfloat16 inference requires an available CUDA device")
            precision_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        else:
            precision_context = nullcontext()
        with precision_context:
            yield {
                "torch_version": str(torch.__version__),
                "inference_dtype": inference_dtype,
                "cudnn_enabled": bool(torch.backends.cudnn.enabled),
                "autocast_enabled": inference_dtype == "bfloat16",
            }
    finally:
        torch.backends.cudnn.enabled = previous_cudnn
