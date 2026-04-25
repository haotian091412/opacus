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
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch


class ClipTracker:
    """
    Tracks gradient clipping statistics across layers and batches.

    This class collects data on how many samples have their gradients clipped
    for each layer and each batch, enabling detailed analysis and visualization
    of gradient clipping behavior.

    Attributes:
        enabled: Whether tracking is enabled.
        layer_names: List of layer names for reference.
        batch_count: Total number of batches tracked.
        clip_ratios: 2D list storing clip ratios [batch][layer].
        per_layer_stats: Dictionary storing per-layer statistics.
        per_batch_stats: Dictionary storing per-batch statistics.
    """

    def __init__(self, enabled: bool = True):
        """
        Initialize the ClipTracker.

        Args:
            enabled: Whether to enable tracking. Defaults to True.
        """
        self.enabled = enabled
        self.layer_names: List[str] = []
        self.batch_count: int = 0
        self.clip_ratios: List[List[float]] = []
        self.per_layer_stats: Dict[str, Dict] = defaultdict(lambda: {
            "min": float('inf'),
            "max": 0.0,
            "mean": 0.0,
            "count": 0,
            "sum": 0.0,
            "clipped_samples_total": 0,
            "total_samples_total": 0,
        })
        self.per_batch_stats: Dict[int, Dict] = defaultdict(lambda: {
            "min": float('inf'),
            "max": 0.0,
            "mean": 0.0,
            "sum": 0.0,
            "layers_count": 0,
        })

    def set_layer_names(self, layer_names: List[str]):
        """
        Set the names of the layers being tracked.

        Args:
            layer_names: List of layer names.
        """
        if not self.enabled:
            return
        self.layer_names = layer_names

    def track_batch(
        self,
        per_layer_clip_ratios: List[float],
        per_layer_clipped_samples: Optional[List[int]] = None,
        per_layer_total_samples: Optional[List[int]] = None,
    ):
        """
        Track clipping statistics for a single batch.

        Args:
            per_layer_clip_ratios: List of clip ratios for each layer.
                Each ratio is (number of clipped samples) / (total samples).
            per_layer_clipped_samples: Optional list of actual clipped sample counts.
            per_layer_total_samples: Optional list of total sample counts.
        """
        if not self.enabled:
            return

        if len(per_layer_clip_ratios) != len(self.layer_names):
            if len(self.layer_names) == 0:
                self.layer_names = [f"layer_{i}" for i in range(len(per_layer_clip_ratios))]
            else:
                raise ValueError(
                    f"Number of layers ({len(per_layer_clip_ratios)}) does not match "
                    f"expected number ({len(self.layer_names)})"
                )

        self.clip_ratios.append(per_layer_clip_ratios)

        batch_stats = self.per_batch_stats[self.batch_count]
        batch_stats["layers_count"] = len(per_layer_clip_ratios)

        for layer_idx, (layer_name, clip_ratio) in enumerate(zip(self.layer_names, per_layer_clip_ratios)):
            layer_stats = self.per_layer_stats[layer_name]
            
            layer_stats["min"] = min(layer_stats["min"], clip_ratio)
            layer_stats["max"] = max(layer_stats["max"], clip_ratio)
            layer_stats["sum"] += clip_ratio
            layer_stats["count"] += 1
            layer_stats["mean"] = layer_stats["sum"] / layer_stats["count"]

            batch_stats["min"] = min(batch_stats["min"], clip_ratio)
            batch_stats["max"] = max(batch_stats["max"], clip_ratio)
            batch_stats["sum"] += clip_ratio

            if per_layer_clipped_samples and layer_idx < len(per_layer_clipped_samples):
                layer_stats["clipped_samples_total"] += per_layer_clipped_samples[layer_idx]
            if per_layer_total_samples and layer_idx < len(per_layer_total_samples):
                layer_stats["total_samples_total"] += per_layer_total_samples[layer_idx]

        batch_stats["mean"] = batch_stats["sum"] / batch_stats["layers_count"]
        self.batch_count += 1

    def track_from_clip_factors(
        self,
        per_layer_clip_factors: List[torch.Tensor],
        layer_names: Optional[List[str]] = None,
    ):
        """
        Track clipping statistics from raw clip factors.

        This is a convenience method that calculates clip ratios from
        the per-sample clip factors and then tracks them.

        Args:
            per_layer_clip_factors: List of tensors where each tensor contains
                clip factors for each sample in a layer. A clip factor < 1.0
                indicates the sample's gradient was clipped.
            layer_names: Optional list of layer names. If not provided and
                layer_names haven't been set yet, generic names will be used.
        """
        if not self.enabled:
            return

        if layer_names:
            self.set_layer_names(layer_names)

        per_layer_clip_ratios = []
        per_layer_clipped_samples = []
        per_layer_total_samples = []

        for clip_factors in per_layer_clip_factors:
            total_samples = len(clip_factors)
            clipped_samples = (clip_factors < 1.0).sum().item()
            clip_ratio = clipped_samples / total_samples if total_samples > 0 else 0.0

            per_layer_clip_ratios.append(clip_ratio)
            per_layer_clipped_samples.append(clipped_samples)
            per_layer_total_samples.append(total_samples)

        self.track_batch(
            per_layer_clip_ratios=per_layer_clip_ratios,
            per_layer_clipped_samples=per_layer_clipped_samples,
            per_layer_total_samples=per_layer_total_samples,
        )

    def get_3d_data(self) -> Dict:
        """
        Get data formatted for 3D visualization.

        Returns:
            Dictionary containing:
            - x: Layer names (x-axis labels)
            - y: Batch indices (y-axis labels)
            - z: Clip ratios as a 2D list [batch][layer]
            - layer_names: List of layer names
            - batch_count: Number of batches
            - layer_count: Number of layers
        """
        if not self.enabled:
            return {
                "x": [],
                "y": [],
                "z": [],
                "layer_names": [],
                "batch_count": 0,
                "layer_count": 0,
            }

        return {
            "x": self.layer_names,
            "y": list(range(self.batch_count)),
            "z": self.clip_ratios,
            "layer_names": self.layer_names,
            "batch_count": self.batch_count,
            "layer_count": len(self.layer_names),
        }

    def get_summary(self) -> Dict:
        """
        Get a summary of the clipping statistics.

        Returns:
            Dictionary containing overall and per-layer statistics.
        """
        if not self.enabled:
            return {
                "enabled": False,
                "batch_count": 0,
                "layer_count": 0,
                "overall": {},
                "per_layer": {},
                "per_batch": {},
            }

        all_ratios = []
        for batch_ratios in self.clip_ratios:
            all_ratios.extend(batch_ratios)

        overall_stats = {
            "min": min(all_ratios) if all_ratios else 0.0,
            "max": max(all_ratios) if all_ratios else 0.0,
            "mean": sum(all_ratios) / len(all_ratios) if all_ratios else 0.0,
            "total_samples_tracked": sum(
                layer["total_samples_total"] for layer in self.per_layer_stats.values()
            ),
            "total_clipped_samples": sum(
                layer["clipped_samples_total"] for layer in self.per_layer_stats.values()
            ),
        }

        per_layer_summary = {}
        for layer_name, stats in self.per_layer_stats.items():
            per_layer_summary[layer_name] = {
                "min": stats["min"] if stats["min"] != float('inf') else 0.0,
                "max": stats["max"],
                "mean": stats["mean"],
                "clipped_samples_total": stats["clipped_samples_total"],
                "total_samples_total": stats["total_samples_total"],
            }

        per_batch_summary = {}
        for batch_idx, stats in self.per_batch_stats.items():
            per_batch_summary[str(batch_idx)] = {
                "min": stats["min"] if stats["min"] != float('inf') else 0.0,
                "max": stats["max"],
                "mean": stats["mean"],
            }

        return {
            "enabled": True,
            "batch_count": self.batch_count,
            "layer_count": len(self.layer_names),
            "overall": overall_stats,
            "per_layer": per_layer_summary,
            "per_batch": per_batch_summary,
        }

    def export_to_json(self, filepath: str):
        """
        Export all tracking data to a JSON file.

        Args:
            filepath: Path to the JSON file to write.
        """
        data = {
            "summary": self.get_summary(),
            "3d_data": self.get_3d_data(),
            "raw_clip_ratios": self.clip_ratios,
        }
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

    def reset(self):
        """
        Reset all tracking data.
        """
        self.batch_count = 0
        self.clip_ratios = []
        self.per_layer_stats.clear()
        self.per_batch_stats.clear()


_clip_tracker_instance: Optional[ClipTracker] = None


def get_clip_tracker(enabled: bool = True) -> ClipTracker:
    """
    Get the global ClipTracker instance.

    Args:
        enabled: Whether to enable tracking if creating a new instance.

    Returns:
        The global ClipTracker instance.
    """
    global _clip_tracker_instance
    if _clip_tracker_instance is None:
        _clip_tracker_instance = ClipTracker(enabled=enabled)
    return _clip_tracker_instance


def set_clip_tracker(tracker: Optional[ClipTracker]):
    """
    Set the global ClipTracker instance.

    Args:
        tracker: The ClipTracker instance to set, or None to reset.
    """
    global _clip_tracker_instance
    _clip_tracker_instance = tracker
