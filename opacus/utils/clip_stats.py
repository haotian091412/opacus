# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Any, Callable
from collections import defaultdict

import torch


@dataclass
class ClipStatsPerBatch:
    batch_idx: int
    epoch: int
    layer_name: str
    total_samples: int
    clipped_samples: int
    clip_ratio: float
    avg_clip_factor: float
    min_clip_factor: float
    max_clip_factor: float


class GradientClipTracker:
    def __init__(self, track_per_layer: bool = True):
        self.track_per_layer = track_per_layer
        self._stats: List[ClipStatsPerBatch] = []
        self._batch_counter: int = 0
        self._epoch_counter: int = 0
        self._layer_names: Optional[List[str]] = None
        self._on_clip_callback: Optional[Callable] = None

    def set_layer_names(self, layer_names: List[str]) -> None:
        self._layer_names = layer_names

    def get_layer_names(self) -> Optional[List[str]]:
        return self._layer_names

    def set_on_clip_callback(self, callback: Optional[Callable]) -> None:
        self._on_clip_callback = callback

    def start_epoch(self) -> None:
        self._epoch_counter += 1

    def track_clip(
        self,
        clip_factors: torch.Tensor,
        layer_idx: Optional[int] = None,
        layer_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        total_samples = clip_factors.numel()
        clipped_mask = clip_factors < 1.0
        clipped_samples = clipped_mask.sum().item()
        clip_ratio = clipped_samples / total_samples if total_samples > 0 else 0.0

        avg_clip_factor = clip_factors.mean().item()
        min_clip_factor = clip_factors.min().item() if total_samples > 0 else 0.0
        max_clip_factor = clip_factors.max().item() if total_samples > 0 else 0.0

        if layer_name is None and layer_idx is not None and self._layer_names:
            layer_name = self._layer_names[layer_idx]
        elif layer_name is None:
            layer_name = f"layer_{layer_idx if layer_idx is not None else 0}"

        stat = ClipStatsPerBatch(
            batch_idx=self._batch_counter,
            epoch=self._epoch_counter,
            layer_name=layer_name,
            total_samples=total_samples,
            clipped_samples=clipped_samples,
            clip_ratio=clip_ratio,
            avg_clip_factor=avg_clip_factor,
            min_clip_factor=min_clip_factor,
            max_clip_factor=max_clip_factor,
        )
        self._stats.append(stat)

        result = {
            "layer_name": layer_name,
            "clip_ratio": clip_ratio,
            "clipped_samples": clipped_samples,
            "total_samples": total_samples,
            "avg_clip_factor": avg_clip_factor,
        }

        if self._on_clip_callback:
            self._on_clip_callback(result)

        return result

    def track_global_clip(
        self,
        clip_factors: torch.Tensor,
    ) -> List[Dict[str, Any]]:
        results = []
        result = self.track_clip(clip_factors, layer_idx=0, layer_name="global")
        results.append(result)
        return results

    def increment_batch(self) -> None:
        self._batch_counter += 1

    def get_stats(self) -> List[ClipStatsPerBatch]:
        return self._stats.copy()

    def get_stats_as_dict(self) -> List[Dict[str, Any]]:
        return [asdict(stat) for stat in self._stats]

    def get_3d_grid_data(self) -> Dict[str, Any]:
        if not self._stats:
            return {
                "layers": [],
                "batches": [],
                "epochs": [],
                "clip_ratios": [],
                "avg_clip_factors": [],
                "metadata": {
                    "total_batches": 0,
                    "total_layers": 0,
                    "total_epochs": 0,
                }
            }

        layers = sorted(list(set(stat.layer_name for stat in self._stats)))
        batches = sorted(list(set(stat.batch_idx for stat in self._stats)))
        epochs = sorted(list(set(stat.epoch for stat in self._stats)))

        layer_to_idx = {name: i for i, name in enumerate(layers)}
        batch_to_idx = {b: i for i, b in enumerate(batches)}

        clip_ratio_grid = [[0.0 for _ in range(len(layers))] for _ in range(len(batches))]
        avg_clip_factor_grid = [[0.0 for _ in range(len(layers))] for _ in range(len(batches))]

        for stat in self._stats:
            batch_idx = batch_to_idx[stat.batch_idx]
            layer_idx = layer_to_idx[stat.layer_name]
            clip_ratio_grid[batch_idx][layer_idx] = stat.clip_ratio
            avg_clip_factor_grid[batch_idx][layer_idx] = stat.avg_clip_factor

        return {
            "layers": layers,
            "batches": batches,
            "epochs": epochs,
            "clip_ratios": clip_ratio_grid,
            "avg_clip_factors": avg_clip_factor_grid,
            "raw_stats": self.get_stats_as_dict(),
            "metadata": {
                "total_batches": len(batches),
                "total_layers": len(layers),
                "total_epochs": len(epochs),
                "max_clip_ratio": max(stat.clip_ratio for stat in self._stats),
                "min_clip_ratio": min(stat.clip_ratio for stat in self._stats),
                "avg_clip_ratio": sum(stat.clip_ratio for stat in self._stats) / len(self._stats),
            }
        }

    def save_to_json(self, filepath: str) -> None:
        data = self.get_3d_grid_data()
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def load_from_json(self, filepath: str) -> None:
        with open(filepath, 'r') as f:
            data = json.load(f)

        self._stats = []
        for raw_stat in data.get("raw_stats", []):
            stat = ClipStatsPerBatch(**raw_stat)
            self._stats.append(stat)

        if "layers" in data:
            self._layer_names = data["layers"]
        if self._stats:
            self._batch_counter = max(stat.batch_idx for stat in self._stats) + 1
            self._epoch_counter = max(stat.epoch for stat in self._stats)

    def reset(self) -> None:
        self._stats = []
        self._batch_counter = 0
        self._epoch_counter = 0
        self._layer_names = None


class ClipTrackerFactory:
    _instance: Optional[GradientClipTracker] = None

    @classmethod
    def get_instance(cls) -> GradientClipTracker:
        if cls._instance is None:
            cls._instance = GradientClipTracker()
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        cls._instance = None
