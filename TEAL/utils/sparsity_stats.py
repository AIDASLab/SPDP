from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any, Dict, Optional, Tuple


try:  # pragma: no cover - optional dependency
    import wandb  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    wandb = None


@dataclass
class _RunningStats:
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self.m2 += delta * delta2

    def to_dict(self) -> Dict[str, float]:
        if self.count <= 0:
            return {"count": 0, "mean": 0.0, "std": 0.0}
        if self.count == 1:
            return {"count": 1, "mean": float(self.mean), "std": 0.0}
        variance = self.m2 / (self.count - 1)
        return {"count": int(self.count), "mean": float(self.mean), "std": float(max(variance, 0.0) ** 0.5)}


_LOCK = Lock()
_GLOBAL_STATS: Dict[str, _RunningStats] = {
    "dp_activation_sparsity": _RunningStats(),
    "overlapping_sparsity": _RunningStats(),
}
_BY_LOCATION: Dict[str, Dict[str, _RunningStats]] = {}
_BY_LAYER_LOCATION: Dict[Tuple[int, str], Dict[str, _RunningStats]] = {}


def _ensure_bucket(
    container: Dict[Any, Dict[str, _RunningStats]],
    key: Any,
) -> Dict[str, _RunningStats]:
    if key not in container:
        container[key] = {
            "dp_activation_sparsity": _RunningStats(),
            "overlapping_sparsity": _RunningStats(),
        }
    return container[key]


def reset_sparsity_stats() -> None:
    with _LOCK:
        for metric in _GLOBAL_STATS.values():
            metric.count = 0
            metric.mean = 0.0
            metric.m2 = 0.0
        _BY_LOCATION.clear()
        _BY_LAYER_LOCATION.clear()


def safe_wandb_log(payload: Dict[str, Any]) -> None:
    if wandb is None:
        return
    run = getattr(wandb, "run", None)
    if run is None:
        return
    run.log(payload)


def record_sparsity(
    *,
    location: str,
    layer_idx: Optional[int],
    dp_activation_sparsity: Optional[float] = None,
    overlapping_sparsity: Optional[float] = None,
    log_to_wandb: bool = True,
) -> None:
    layer_idx_value = -1 if layer_idx is None else int(layer_idx)

    with _LOCK:
        by_loc = _ensure_bucket(_BY_LOCATION, location)
        by_layer_loc = _ensure_bucket(_BY_LAYER_LOCATION, (layer_idx_value, location))

        if dp_activation_sparsity is not None:
            val = float(dp_activation_sparsity)
            _GLOBAL_STATS["dp_activation_sparsity"].update(val)
            by_loc["dp_activation_sparsity"].update(val)
            by_layer_loc["dp_activation_sparsity"].update(val)

        if overlapping_sparsity is not None:
            val = float(overlapping_sparsity)
            _GLOBAL_STATS["overlapping_sparsity"].update(val)
            by_loc["overlapping_sparsity"].update(val)
            by_layer_loc["overlapping_sparsity"].update(val)

    if log_to_wandb:
        payload: Dict[str, Any] = {"layer_idx": layer_idx_value, "location": location}
        if dp_activation_sparsity is not None:
            payload["dp_activation_sparsity"] = float(dp_activation_sparsity)
        if overlapping_sparsity is not None:
            payload["overlapping_sparsity"] = float(overlapping_sparsity)
        safe_wandb_log(payload)


def get_sparsity_stats() -> Dict[str, Any]:
    with _LOCK:
        global_stats = {name: stats.to_dict() for name, stats in _GLOBAL_STATS.items()}
        by_location = {
            location: {name: stats.to_dict() for name, stats in metrics.items()}
            for location, metrics in _BY_LOCATION.items()
        }
        by_layer_location = {
            f"layer{layer_idx}.{location}": {name: stats.to_dict() for name, stats in metrics.items()}
            for (layer_idx, location), metrics in _BY_LAYER_LOCATION.items()
        }

    return {
        "global": global_stats,
        "by_location": by_location,
        "by_layer_location": by_layer_location,
    }
