""" NOTE: ALL CODE WRITTEN WITH ChatGPT
utils.py -- utility helpers for the thermometer encoding reproduction project.

Drop this file into src/ and import functions like:
    from src.utils import seed_everything, ensure_dir, save_checkpoint, accuracy

Functions included:
- seed_everything(seed)
- ensure_dir(path)
- save_checkpoint(state, path)
- load_checkpoint(path, model, optimizer=None, map_location=None)
- accuracy(output_logits, target)
- avg_meter class (simple running average)
- timeit context manager (measure wall-clock seconds)
- subset_indices(n, max_examples) helper for quick debug subsets
"""

import os
import random
import time
from contextlib import contextmanager
from typing import Optional, Dict, Any

import torch
import numpy as np


def seed_everything(seed: int = 42) -> None:
    """
    Seed python, numpy, and torch for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # For CUDA determinism (may slow down training)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str) -> None:
    """
    Make directory if it does not exist.
    """
    os.makedirs(path, exist_ok=True)


def save_checkpoint(state: Dict[str, Any], path: str) -> None:
    """
    Save checkpoint dictionary (model state + optimizer + extra metadata).
    Example:
        save_checkpoint({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optim_state': optimizer.state_dict()
        }, './results/checkpoint.pt')
    """
    ensure_dir(os.path.dirname(path) or '.')
    torch.save(state, path)


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Load checkpoint and restore model (and optimizer if provided).
    Returns the loaded checkpoint dict.
    """
    if map_location is None:
        map_location = 'cuda' if torch.cuda.is_available() else 'cpu'
    checkpoint = torch.load(path, map_location=map_location)
    if 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        # allow older style where the file saved state_dict directly
        try:
            model.load_state_dict(checkpoint)
        except Exception:
            raise RuntimeError("Loaded checkpoint does not contain 'model_state' and is not a raw state_dict.")
    if optimizer is not None and 'optim_state' in checkpoint:
        optimizer.load_state_dict(checkpoint['optim_state'])
    return checkpoint


def accuracy(output_logits: torch.Tensor, target: torch.Tensor, topk=(1,)) -> list:
    """
    Computes the accuracy@k for the specified values of k
    Args:
      output_logits: Tensor (N, C)
      target: Tensor (N,) with int labels
      topk: tuple of k's

    Returns:
      list of accuracies (as percentages) corresponding to each k in topk
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output_logits.topk(maxk, 1, True, True)  # (N, maxk)
        pred = pred.t()  # (maxk, N)
        correct = pred.eq(target.view(1, -1).expand_as(pred))  # (maxk, N)

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append((correct_k.mul_(100.0 / batch_size)).item())
        return res


class AvgMeter:
    """
    Simple running average tracker (for loss/accuracy).
    Usage:
        meter = AvgMeter()
        meter.update(value, n=1)
        meter.avg
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.sum = 0.0
        self.cnt = 0
        self.avg = 0.0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.cnt += n
        self.avg = self.sum / self.cnt if self.cnt > 0 else 0.0


@contextmanager
def timeit(name: Optional[str] = None):
    """
    Context manager to measure wall-clock time.
    Usage:
        with timeit('epoch'):
            train_one_epoch(...)
    """
    t0 = time.time()
    yield
    t1 = time.time()
    if name:
        print(f"[timeit] {name}: {t1 - t0:.3f}s")
    else:
        print(f"[timeit] elapsed: {t1 - t0:.3f}s")


def subset_indices(n: int, max_examples: int = 2000) -> list:
    """
    Helper that returns a list of indices (0..n-1) limited to max_examples.
    Useful to create quick Subset(dataset, subset_indices(len(dataset))).
    """
    if n <= max_examples:
        return list(range(n))
    else:
        return list(range(max_examples))
