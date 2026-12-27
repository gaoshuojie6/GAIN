"""
Trainer v4 — global step driven, minimal & sufficient.

设计原则:
  1. 全面以 global optimizer step 为唯一单位，去掉 epoch 概念
  2. Checkpoint: step_{global_step:06d}.pt + latest.pt 软链接
  3. Scheduler 按 global step 更新，创建时 total_steps = train_steps
  4. NaN 防御极简: 数据 clamp+nan_to_num; loss NaN → dummy backward + warning
  5. SingleCaseEvaluator 频率由 c.gen_every_steps 控制（global step 间隔）

对外兼容:
  - WSD / make_wsd 保留原签名
  - load_model / save_model 保留为兼容层（可读旧命名，写新命名）
  - DiffusionTrainer / SupervisedTrainer 构造参数增加 train_steps
"""

import os, math, glob, warnings, itertools
from pathlib import Path
from collections import deque
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import _LRScheduler
from accelerate import Accelerator
from tqdm import tqdm

from .gsj_loss import CompositeLoss
from .timestepsampler import UniformSampler, BaseTimestepSampler


# =============================================================================
# Utilities
# =============================================================================

def summarize_model(model, title="Model", detailed=False):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable = total - trainable
    size_mb = total * 4 / (1024 ** 2)
    lines = [
        f"{'='*60}",
        f"  {title} Parameter Summary",
        f"{'='*60}",
        f"  Total params       : {total:>15,}",
        f"  Trainable params   : {trainable:>15,}",
        f"  Non-trainable params: {non_trainable:>14,}",
        f"  Est. size (fp32)   : {size_mb:>14.2f} MB",
        f"{'='*60}",
    ]
    if detailed:
        lines.append("  Per-module breakdown:")
        for name, module in model.named_modules():
            if name == "":
                continue
            n = sum(p.numel() for p in module.parameters())
            if n == 0:
                continue
            t = sum(p.numel() for p in module.parameters() if p.requires_grad)
            lines.append(f"    {name:50s}  {n:>12,}  (trainable {t:>12,})")
        lines.append(f"{'='*60}")
    print("\n" + "\n".join(lines) + "\n", flush=True)


def dataset2dataloader(dataset, batch_size=1, num_workers=4):
    kwargs = dict(
        dataset=dataset, batch_size=batch_size, shuffle=True, drop_last=True, pin_memory=True
    )
    if num_workers == 0:
        return DataLoader(num_workers=0, **kwargs)
    import platform
    if platform.system() == "Linux":
        return DataLoader(
            num_workers=num_workers, persistent_workers=True, prefetch_factor=2, **kwargs
        )
    else:
        import multiprocessing
        multiprocessing.set_start_method("spawn", force=True)
        return DataLoader(
            num_workers=num_workers,
            persistent_workers=True,
            prefetch_factor=2,
            multiprocessing_context="spawn",
            **kwargs,
        )


def prepare_batch(raw_batch, device):
    if isinstance(raw_batch, dict):
        return {
            k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in raw_batch.items()
        }
    elif isinstance(raw_batch, (list, tuple)):
        return {
            "x": raw_batch[0].to(device, non_blocking=True),
            "target": raw_batch[1].to(device, non_blocking=True),
        }
    else:
        return {"x": raw_batch.to(device, non_blocking=True)}


# =============================================================================
# WSD Scheduler (unchanged API)
# =============================================================================

class WSD(_LRScheduler):
    def __init__(
        self,
        optimizer,
        warmup_steps: int,
        stable_steps: int,
        decay_steps: int,
        max_lr: float,
        min_lr: float = 1e-6,
        last_epoch: int = -1,
    ):
        self.warmup_steps = warmup_steps
        self.stable_steps = stable_steps
        self.decay_steps = decay_steps
        self.max_lr = max_lr
        self.min_lr = min_lr if min_lr is not None else max_lr * 0.01
        self.total_steps = warmup_steps + stable_steps + decay_steps
        for pg in optimizer.param_groups:
            if "initial_lr" not in pg:
                pg["initial_lr"] = pg.get("lr", max_lr)
        super().__init__(optimizer, last_epoch)
        print(
            f"[WSD] warmup={warmup_steps}, stable={stable_steps}, decay={decay_steps}, "
            f"total={self.total_steps}, max_lr={max_lr}, min_lr={min_lr}"
        )

    def get_lr(self):
        s = self.last_epoch
        if s < self.warmup_steps:
            lr = self.min_lr + (self.max_lr - self.min_lr) * s / max(1, self.warmup_steps)
        elif s < self.warmup_steps + self.stable_steps:
            lr = self.max_lr
        elif s < self.total_steps:
            p = (s - self.warmup_steps - self.stable_steps) / max(1, self.decay_steps)
            lr = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (1 + math.cos(math.pi * p))
        else:
            lr = self.min_lr
        return [lr for _ in self.base_lrs]

    def state_dict(self):
        return {
            "last_epoch": self.last_epoch,
            "_step_count": self._step_count,
            "_get_lr_called_within_step": self._get_lr_called_within_step,
            "_last_lr": self._last_lr,
        }

    def load_state_dict(self, state_dict):
        self.last_epoch = state_dict["last_epoch"]
        self._step_count = state_dict["_step_count"]
        self._get_lr_called_within_step = state_dict.get("_get_lr_called_within_step", False)
        self._last_lr = state_dict.get("_last_lr", None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.get_lr()


def make_wsd(optimizer, total_steps, max_lr, minlr_ratio=0.01):
    return WSD(
        optimizer,
        total_steps // 7,
        5 * total_steps // 7,
        total_steps // 7,
        max_lr,
        max_lr * minlr_ratio,
    )


# =============================================================================
# Lightweight EMA
# =============================================================================

class EMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].lerp_(param.data, 1 - self.decay)

    def apply_shadow(self, model: nn.Module):
        self.backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model: nn.Module):
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.backup:
                param.data.copy_(self.backup[name])
        self.backup.clear()

    def state_dict(self):
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state_dict, strict=False):
        self.decay = state_dict["decay"]
        self.shadow = state_dict["shadow"]


# =============================================================================
# Checkpoint helpers (backward-compatible wrappers)
# =============================================================================

def save_model(
    model,
    epoch,
    train_loss,
    model_save_dir,
    valid_loss=-9999.0,
    htloss=-9999.0,
    mtloss=-9999.0,
    ltloss=-9999.0,
    hvloss=-9999.0,
    mvloss=-9999.0,
    lvloss=-9999.0,
    optimizer=None,
    scheduler=None,
    ema_state_dict=None,
    ema_model_state_dict=None,
    step=None,
    global_step=None,
):
    """兼容旧接口，统一写成 step_*.pt 格式。"""
    model_save_dir = Path(model_save_dir)
    model_save_dir.mkdir(parents=True, exist_ok=True)
    gs = global_step if global_step is not None else (step if step is not None else epoch)
    tag = f"step_{gs:06d}"
    path = model_save_dir / f"{tag}.pt"
    state = {
        "global_step": gs,
        "model": model.state_dict(),
        "train_loss": train_loss,
        "valid_loss": valid_loss,
        "htloss": htloss,
        "mtloss": mtloss,
        "ltloss": ltloss,
        "hvloss": hvloss,
        "mvloss": mvloss,
        "lvloss": lvloss,
    }
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    if scheduler is not None:
        state["scheduler"] = scheduler.state_dict()
    if ema_state_dict is not None:
        state["ema"] = ema_state_dict
        state["ema_state_dict"] = ema_state_dict  # backward compat
    if ema_model_state_dict is not None:
        state["ema_model"] = ema_model_state_dict
        state["ema_model_state_dict"] = ema_model_state_dict  # backward compat
    torch.save(state, path)
    latest = model_save_dir / "latest.pt"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(path.name)
    return str(path)


def load_model(
    model,
    model_save_dir,
    load_step=-1,
    mode="normal",
    optimizer=None,
    scheduler=None,
    ema=None,
    ema_model=None,
):
    """兼容旧接口。优先读 step_*.pt，fallback 到旧命名。"""
    model_save_dir = Path(model_save_dir)
    device = next(model.parameters()).device

    # 新命名
    step_files = sorted(
        model_save_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1])
    )
    # 旧命名 fallback
    old_files = list(model_save_dir.glob("latest_epoch*_*.pth")) + list(
        model_save_dir.glob("latest_step*_*.pth")
    )

    ckpt_path = None
    if load_step == -1:
        candidates = step_files + old_files
        if not candidates:
            raise FileNotFoundError(f"No checkpoint in {model_save_dir}")
        ckpt_path = max(candidates, key=lambda p: p.stat().st_mtime)
    else:
        if step_files:
            matches = [p for p in step_files if int(p.stem.split("_")[1]) == load_step]
            if matches:
                ckpt_path = matches[-1]
        if ckpt_path is None and old_files:
            for p in old_files:
                try:
                    ckpt = torch.load(p, map_location="cpu")
                    if ckpt.get("global_step") == load_step or ckpt.get("epoch") == load_step:
                        ckpt_path = p
                        break
                except Exception:
                    continue

    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found for load_step={load_step} in {model_save_dir}")

    checkpoint = torch.load(ckpt_path, map_location=device)
    missing, unexpected = model.load_state_dict(checkpoint["model"], strict=False)
    if missing:
        print(f"[Model] Missing keys ({len(missing)}): {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"[Model] Unexpected keys ({len(unexpected)}): {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    if ema is not None:
        if "ema" in checkpoint:
            ema.load_state_dict(checkpoint["ema"], strict=False)
            print(f"[Model] Loaded EMA state from {ckpt_path}")
        elif "ema_state_dict" in checkpoint:
            ema.load_state_dict(checkpoint["ema_state_dict"], strict=False)
            print(f"[Model] Loaded EMA state from {ckpt_path}")

    if ema_model is not None:
        if "ema_model" in checkpoint:
            ema_model.load_state_dict(checkpoint["ema_model"], strict=False)
            print(f"[Model] Loaded EMA model weights from {ckpt_path}")
        elif "ema_model_state_dict" in checkpoint:
            ema_model.load_state_dict(checkpoint["ema_model_state_dict"], strict=False)
            print(f"[Model] Loaded EMA model weights from {ckpt_path}")

    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])

    # 返回值: step 优先，旧 checkpoint 没有 global_step 则回退到 epoch
    step = checkpoint.get("global_step")
    if step is None:
        step = checkpoint.get("epoch", 0)
    print(f"[Model] Loaded from {ckpt_path} (step={step})")
    return model, step, checkpoint.get("train_loss", 0), checkpoint.get("valid_loss", 0)



# =============================================================================
# Base Trainer
# =============================================================================

class BaseTrainer:
    def __init__(self, c, model, trainset, validset, optimizer, train_steps: int, scheduler=None):
        self.c = c
        self.train_steps = train_steps

        # grad accum
        world_size = int(os.environ.get("WORLD_SIZE", "1"))
        if getattr(c, "target_effective_batch_size", 0) > 0:
            self.grad_accum_steps = max(
                1, c.target_effective_batch_size // (c.batch_size * world_size)
            )
            print(
                f"[Trainer] auto grad_accum: target_effective_bs={c.target_effective_batch_size}, "
                f"world_size={world_size}, bs={c.batch_size} => grad_accum={self.grad_accum_steps}"
            )
        else:
            self.grad_accum_steps = getattr(c, "grad_accum_steps", 1)
            print(f"[Trainer] manual grad_accum={self.grad_accum_steps}")

        self.accelerator = Accelerator(
            mixed_precision=getattr(c, "mixed_precision", "no"),
            gradient_accumulation_steps=self.grad_accum_steps,
        )
        self.device = self.accelerator.device
        self.is_main = self.accelerator.is_main_process

        # dataloaders
        self.trainloader = dataset2dataloader(
            trainset, batch_size=c.batch_size, num_workers=getattr(c, "num_workers", 4)
        )
        self.validloader = (
            dataset2dataloader(validset, batch_size=c.batch_size, num_workers=getattr(c, "num_workers", 4))
            if validset is not None
            else None
        )

        # prepare
        self.model, self.optimizer, self.trainloader = self.accelerator.prepare(
            model, optimizer, self.trainloader
        )
        if self.validloader:
            self.validloader = self.accelerator.prepare(self.validloader)

        # scheduler: 外部没传则自动按 train_steps 创建 WSD
        if scheduler is not None:
            self.scheduler = scheduler
        else:
            # 允许通过 config 自定义比例；否则使用默认 1:5:1
            # accelerate 的 AcceleratedScheduler 在 split_batches=False（默认）时，
            # 每个 global optimizer step 会底层调用 scheduler.step() npc 次，
            # 因此 WSD 参数需乘 npc 才能对齐实际 step 计数。
            # NOTE: 若未来设置 Accelerator(split_batches=True)，需去掉 *npc。
            npc = self.accelerator.num_processes
            wsd_warmup = getattr(c, "wsd_warmup_steps", None)
            if wsd_warmup is None:
                wsd_warmup = train_steps // 7
            wsd_stable = getattr(c, "wsd_stable_steps", None)
            if wsd_stable is None:
                wsd_stable = 5 * train_steps // 7
            wsd_decay = getattr(c, "wsd_decay_steps", None)
            if wsd_decay is None:
                wsd_decay = max(train_steps - wsd_warmup - wsd_stable, 1)
            wsd_minlr = getattr(c, "wsd_min_lr", None)
            if wsd_minlr is None:
                wsd_minlr = c.lr * 0.01
            self.scheduler = WSD(
                optimizer,
                warmup_steps=wsd_warmup * npc,
                stable_steps=wsd_stable * npc,
                decay_steps=wsd_decay * npc,
                max_lr=c.lr,
                min_lr=wsd_minlr,
            )
        self.scheduler = self.accelerator.prepare(self.scheduler)

        # EMA
        if getattr(c, "use_ema", False):
            self.ema = EMA(self.unwrap_model(), decay=getattr(c, "ema_decay", 0.999))
        else:
            self.ema = None

        # state
        self.global_step = 0
        self.model_dir = Path(getattr(c, "model_dir", "."))
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # loss tracking (global average since last checkpoint)
        self._global_loss_sum = 0.0
        self._global_loss_count = 0

        if self.is_main:
            summarize_model(self.unwrap_model(), title="Architecture", detailed=False)

    def unwrap_model(self):
        return self.accelerator.unwrap_model(self.model)

    def _get_ema_model_state_dict(self):
        """Return model state_dict with EMA shadow applied. Used for inference checkpoint."""
        if self.ema is None:
            return None
        model = self.unwrap_model()
        self.ema.apply_shadow(model)
        state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.ema.restore(model)
        return state

    # ------------------------------------------------------------------
    # Hooks for subclasses
    # ------------------------------------------------------------------
    def _setup_fit_counters(self):
        """Hook: called at the beginning of fit() to initialize step-based counters."""
        pass

    def _on_step_end(self):
        """Hook: called after save check, before valid check.
        Return True to break the inner loop early."""
        return False

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------
    def save(self, tag=None, loss=None):
        if not self.is_main:
            return
        tag = tag or f"step_{self.global_step:06d}"
        if loss is not None:
            tag = f"{tag}_{loss:.4f}"
        path = self.model_dir / f"{tag}.pt"
        state = {
            "global_step": self.global_step,
            "model": self.unwrap_model().state_dict(),
            "ema": self.ema.state_dict() if self.ema else None,
            "ema_model": self._get_ema_model_state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        torch.save(state, path)
        latest = self.model_dir / "latest.pt"
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        latest.symlink_to(path.name)
        self._cleanup_old_ckpts(getattr(self.c, "save_max_keep_steps", 0))
        # reset global loss tracking on checkpoint
        self._global_loss_sum = 0.0
        self._global_loss_count = 0
        return str(path)

    def _cleanup_old_ckpts(self, max_keep):
        if max_keep <= 0:
            return
        files = sorted(self.model_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        for p in files[:-max_keep]:
            p.unlink()
            if self.is_main:
                print(f"[Trainer] Removed old checkpoint: {p}")

    def resume(self, load_step=-1, path=None):
        """
        load_step:
            -1: load latest.pt (default)
             0: do nothing (start from scratch)
             N: load checkpoint with global_step == N
        path: explicit checkpoint path, overrides load_step
        """
        if load_step == 0 and path is None:
            return

        if path is None:
            if load_step > 0:
                step_files = sorted(
                    self.model_dir.glob("step_*.pt"), key=lambda p: int(p.stem.split("_")[1])
                )
                matches = [p for p in step_files if int(p.stem.split("_")[1]) == load_step]
                if matches:
                    path = matches[-1]
                else:
                    if self.is_main:
                        print(
                            f"[Trainer] No checkpoint for step {load_step}, fallback to latest.pt"
                        )
                    path = self.model_dir / "latest.pt"
            else:
                path = self.model_dir / "latest.pt"

        path = Path(path)
        if not path.exists():
            if self.is_main:
                print(f"[Trainer] No checkpoint at {path}, start from scratch")
            return
        ckpt = torch.load(path, map_location="cpu")
        self.unwrap_model().load_state_dict(ckpt["model"], strict=False)
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
            if self.is_main:
                print(f"[Trainer] Resumed optimizer from {path}")
        if self.ema:
            if ckpt.get("ema"):
                self.ema.load_state_dict(ckpt["ema"])
                device = next(self.unwrap_model().parameters()).device
                for k in self.ema.shadow:
                    self.ema.shadow[k] = self.ema.shadow[k].to(device)
                if self.is_main:
                    print(f"[Trainer] Resumed EMA state from {path}")
            elif ckpt.get("ema_model"):
                # Fallback: resume EMA shadow from ema_model weights (old-format compat)
                device = next(self.unwrap_model().parameters()).device
                for name in self.ema.shadow:
                    if name in ckpt["ema_model"]:
                        self.ema.shadow[name] = ckpt["ema_model"][name].to(device)
                if self.is_main:
                    print(f"[Trainer] Resumed EMA shadow from ema_model weights")
        self.global_step = ckpt.get("global_step", 0)
        if self.is_main:
            print(f"[Trainer] Resumed model from {path}: global_step={self.global_step}")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def fit(self):
        self.model.train()
        loss_window = deque(maxlen=50)
        epoch = 0
        valid_every = getattr(self.c, "valid_every_steps", 0)
        save_every = getattr(self.c, "save_every_n_steps", 0)
        log_every = getattr(self.c, "log_every", 50)
        step_loss_sum = 0.0
        step_loss_count = 0
        step_count = 0
        # NOTE(step_count): intentionally starts from 0 regardless of global_step.
        # On resume, we run a full train_steps from the checkpoint (not train_steps - global_step).

        _next_log_step = self.global_step + log_every if log_every > 0 else float('inf')
        _next_save_step = self.global_step + save_every if save_every > 0 else float('inf')
        _next_valid_step = self.global_step + valid_every if valid_every > 0 else float('inf')

        self._setup_fit_counters()

        while step_count < self.train_steps:
            epoch += 1
            if hasattr(self.trainloader.sampler, "set_epoch"):
                self.trainloader.sampler.set_epoch(epoch)

            pbar = tqdm(
                self.trainloader,
                desc=f"epoch{epoch}",
                disable=not self.is_main,
            )
            for raw_batch in pbar:
                with self.accelerator.accumulate(self.model):
                    batch = prepare_batch(raw_batch, self.device)
                    loss = self.compute_loss(batch)

                    loss_finite = bool(torch.isfinite(loss).detach().item())
                    loss_dummy = getattr(loss, '_is_dummy', False)

                    if loss_finite and not loss_dummy:
                        self.accelerator.backward(loss)
                        step_loss_sum += loss.item()
                        step_loss_count += 1
                    else:
                        dummy = torch.zeros((), device=self.device, requires_grad=True)
                        self.accelerator.backward(dummy)
                        if self.is_main:
                            reason = "dummy" if loss_dummy else "nonfinite"
                            print(
                                f"[NaN] global_step={self.global_step}, {reason} loss ignored",
                                flush=True,
                            )

                    if self.accelerator.sync_gradients:
                        if step_loss_count > 0:
                            self.accelerator.clip_grad_norm_(
                                self.model.parameters(), max_norm=1.0
                            )
                            self.optimizer.step()
                            # parameter nan check
                            if self.is_main:
                                has_nan = any(
                                    not torch.isfinite(p).all()
                                    for p in self.unwrap_model().parameters()
                                    if p.requires_grad
                                )
                                if has_nan:
                                    for name, p in self.unwrap_model().named_parameters():
                                        if p.requires_grad and not torch.isfinite(p).all():
                                            print(
                                                f"[param_nan] global_step={self.global_step}, {name}",
                                                flush=True,
                                            )
                                            break
                            if self.scheduler is not None:
                                self.scheduler.step()
                            self.optimizer.zero_grad(set_to_none=True)
                        else:
                            self.optimizer.zero_grad(set_to_none=True)

                        self.global_step += 1
                        step_count += 1
                        if self.ema is not None and step_loss_count > 0:
                            self.ema.update(self.unwrap_model())

                        # average across micro-batches in this step
                        if step_loss_count > 0:
                            loss_val = step_loss_sum / step_loss_count
                        else:
                            loss_val = float("nan")
                        step_loss_sum = 0.0
                        step_loss_count = 0

                        loss_window.append(loss_val)
                        if not math.isnan(loss_val):
                            self._global_loss_sum += loss_val
                            self._global_loss_count += 1

                        avg50 = sum(l for l in loss_window if not math.isnan(l)) / max(
                            len([l for l in loss_window if not math.isnan(l)]), 1
                        )
                        avg_global = (
                            self._global_loss_sum / max(self._global_loss_count, 1)
                        )
                        lr = self.optimizer.param_groups[0]["lr"]
                        if self.is_main:
                            pbar.set_postfix(
                                {
                                    "L": f"{loss_val:.4f}",
                                    "avg50": f"{avg50:.4f}",
                                    "avg_g": f"{avg_global:.4f}",
                                    "lr": f"{lr:.2e}",
                                }
                            )
                            if self.global_step >= _next_log_step:
                                print(
                                    f"step={self.global_step:6d} loss={loss_val:.4f} "
                                    f"avg50={avg50:.4f} avg_global={avg_global:.4f} lr={lr:.2e}",
                                    flush=True,
                                )
                                _next_log_step += log_every

                        if self.global_step >= _next_save_step:
                            self.save(loss=avg_global if self._global_loss_count > 0 else None)
                            _next_save_step += save_every

                        if self._on_step_end():
                            break

                        if self.global_step >= _next_valid_step:
                            self.valid_epoch()
                            _next_valid_step += valid_every

                        if step_count >= self.train_steps:
                            break

        self.save(tag="final")
        if self.is_main:
            print("[Trainer] Training finished.")

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def valid_epoch(self):
        if self.validloader is None:
            return
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        for raw_batch in tqdm(self.validloader, desc="valid", disable=not self.is_main):
            batch = prepare_batch(raw_batch, self.device)
            with torch.no_grad():
                loss = self.compute_loss(batch)
            if torch.isfinite(loss):
                bs = batch.get("x", next(iter(batch.values()))).size(0)
                total_loss += loss.item() * bs
                total_samples += bs
        stats = torch.tensor(
            [total_loss, total_samples], device=self.device, dtype=torch.float64
        )
        stats = self.accelerator.reduce(stats, reduction="sum")
        avg = stats[0].item() / max(stats[1].item(), 1)
        self.model.train()
        if self.is_main:
            print(f"[Valid] step={self.global_step} loss={avg:.6f}")

    def compute_loss(self, batch) -> torch.Tensor:
        raise NotImplementedError


# =============================================================================
# Diffusion Trainer
# =============================================================================

class DiffusionTrainer(BaseTrainer):
    def __init__(
        self,
        c,
        model,
        trainset,
        validset,
        optimizer,
        train_steps: int,
        t_sampler: BaseTimestepSampler = None,
        loss: nn.Module = None,
        scheduler=None,
    ):
        super().__init__(c, model, trainset, validset, optimizer, train_steps, scheduler)
        from .gsj_diffusion import SDE

        self.sde = SDE(device=self.device, pred_type=getattr(c, "pred_type", "noise"))
        self.t_sampler = t_sampler if t_sampler is not None else UniformSampler()
        if loss is None:
            self.loss_fn = CompositeLoss(c, trainset).to(self.device)
        else:
            self.loss_fn = loss.to(self.device) if hasattr(loss, "to") else loss
        self.gen_every_steps = getattr(c, "gen_every_steps", 0)
        self._next_gen_step = 0
        self._gen_dataset = (
            self.validloader.dataset if self.validloader else self.trainloader.dataset
        )

    def _setup_fit_counters(self):
        if self.gen_every_steps > 0:
            self._next_gen_step = self.global_step + self.gen_every_steps
        else:
            self._next_gen_step = float("inf")

    def _on_step_end(self):
        if self.global_step >= self._next_gen_step:
            self.accelerator.wait_for_everyone()
            if self.is_main:
                model = self.unwrap_model()
                self._generation_validation(model, self._gen_dataset, "Main")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if self.ema:
                    self.ema.apply_shadow(model)
                    self._generation_validation(model, self._gen_dataset, "EMA")
                    self.ema.restore(model)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            self.accelerator.wait_for_everyone()
            self.unwrap_model().train()
            self._next_gen_step += self.gen_every_steps
        return False

    def _sample_t(self, batch_size):
        return self.t_sampler.sample(batch_size, self.device)

    def compute_loss(self, batch):
        x0 = batch["x"]
        # sample-level validity mask: [B]
        valid = torch.isfinite(x0).view(x0.size(0), -1).all(dim=1)
        if self.is_main and not valid.all():
            print(f"[x0nan] global_step={self.global_step}, input x0 has NaN/Inf", flush=True)

        if not valid.any():
            # No valid sample in this local batch: keep the trainer moving, but do not update weights.
            loss = torch.zeros((), device=x0.device, requires_grad=True)
            loss._is_dummy = True
            return loss

        if not valid.all():
            batch = {
                k: (v[valid] if isinstance(v, torch.Tensor) and v.ndim > 0 and v.size(0) == x0.size(0) else v)
                for k, v in batch.items()
            }
            x0 = batch["x"]

        x0 = x0.clamp(-20.0, 20.0).nan_to_num(0.0)
        batch["x"] = x0
        t = self._sample_t(x0.size(0))
        xt, noise = self.sde.noisify(x0, t)
        batch["x"] = xt
        pred_noise = self.model(batch, t)
        if self.is_main and not torch.isfinite(pred_noise).all():
            print(f"[prednan] global_step={self.global_step}, pred_noise has NaN/Inf", flush=True)
        target_pred = self.sde.converter(
            pred_noise, t, xt, target_type=getattr(self.c, "loss_target", "noise")
        )
        target_true = self.sde.converter(
            noise, t, xt, target_type=getattr(self.c, "loss_target", "noise")
        )

        result = self.loss_fn(target_pred, target_true, xt=xt, t=t, sde=self.sde)
        return result[0] if isinstance(result, tuple) else result

    def _generation_validation(self, model, dataset_valid, name="Main"):
        """Generate single-case validation (nc + PSD png)."""
        from ddsa_shared.gsj_evaluation import SingleCaseEvaluator
        import random

        random.seed(self.global_step)
        test_idx = random.randint(0, len(dataset_valid) - 1)
        t_max = getattr(self.t_sampler, "max_t", 1.0)
        evaluator = SingleCaseEvaluator(
            self.sde,
            savedir=self.c.model_dir,
            var=getattr(self.c, "var", None),
            plev=getattr(self.c, "plev", None),
            lat=getattr(self.c, "lat", None),
            lon=getattr(self.c, "lon", None),
            dt=0.005,
        )
        evaluator.evaluate(
            model, dataset_valid, test_idx, self.global_step, name=name, t_max=t_max
        )



# =============================================================================
# Supervised Trainer
# =============================================================================

class SupervisedTrainer(BaseTrainer):
    def __init__(self, c, model, trainset, validset, optimizer, train_steps: int, scheduler=None):
        super().__init__(c, model, trainset, validset, optimizer, train_steps, scheduler)
        self.criterion = nn.MSELoss()

    def compute_loss(self, batch):
        inputs = batch["x"].clamp(-20.0, 20.0).nan_to_num(0.0)
        targets = batch.get("target", inputs)
        mask = torch.isfinite(targets)
        outputs = self.model({**batch, "x": inputs})
        loss = self.criterion(outputs * mask, targets * mask)
        return loss
