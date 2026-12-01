from __future__ import annotations

import torch


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 1, 3, 1, 1)


def device_from_cfg(cfg: dict, logger=None) -> str:
    req = cfg["training"].get("device", "auto")
    value = str(req).strip().lower()
    if value == "cpu":
        if logger is not None:
            logger.warning("CPU device requested by the config.")
        return "cpu"
    if value in {"", "auto", "cuda"}:
        if not torch.cuda.is_available():
            if value == "auto":
                if logger is not None:
                    logger.warning("CUDA not available. Using the CPU for device 'auto'.")
                return "cpu"
            raise RuntimeError("CUDA was requested but is not available.")
        return "cuda:0"
    idx = int(value)
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device {idx} was requested, but CUDA is not available.")
    if idx >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {idx} was requested, but only {torch.cuda.device_count()} device(s) are available.")
    return f"cuda:{idx}"


def configure_cuda(cfg: dict, device: str, logger=None) -> None:
    if device == "cpu":
        return
    if bool(cfg["training"].get("allow_tf32", True)):
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = bool(cfg["training"].get("cudnn_benchmark", True))
    if logger is not None:
        logger.info("CUDA device: %s", torch.cuda.get_device_name(int(device.split(":")[1])))


def assert_cuda_device(device: str, label: str = "runtime") -> None:
    if device == "cpu":
        raise RuntimeError(f"{label}: CPU is not allowed. Configure a valid CUDA GPU.")
    if not torch.cuda.is_available():
        raise RuntimeError(f"{label}: CUDA is not available.")
    idx = int(device.split(":")[1]) if ":" in device else 0
    if idx >= torch.cuda.device_count():
        raise RuntimeError(f"{label}: CUDA device {idx} is not available.")


def model_device_name(model: torch.nn.Module) -> str:
    try:
        return str(next(model.parameters()).device)
    except StopIteration:
        return "no_parameters"


def maybe_channels_last(model: torch.nn.Module, cfg: dict, device: str, logger=None) -> torch.nn.Module:
    if device == "cpu" or not bool(cfg["training"].get("channels_last", False)):
        return model
    try:
        return model.to(memory_format=torch.channels_last)
    except Exception as exc:
        if logger is not None:
            logger.warning("channels_last not applied to the weights: %s", str(exc).splitlines()[0][:120])
        return model


def prepare_video(
    video: torch.Tensor,
    device: str,
    normalize_on_gpu: bool,
    mean: torch.Tensor | None = None,
    std: torch.Tensor | None = None,
) -> torch.Tensor:
    video = video.to(device, non_blocking=True)
    if normalize_on_gpu or not torch.is_floating_point(video):
        if mean is None:
            mean = IMAGENET_MEAN.to(device=device, non_blocking=True)
        if std is None:
            std = IMAGENET_STD.to(device=device, non_blocking=True)
        video = video.float().div_(255.0)
        video = (video - mean) / std
    return video
