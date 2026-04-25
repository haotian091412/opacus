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

from typing import Callable, List, Optional, Union

import torch
from torch import nn
from torch.optim import Optimizer

from opacus.optimizers.optimizer import (
    DPOptimizer,
    _check_processed_flag,
    _mark_as_processed,
)
from opacus.optimizers.perlayeroptimizer import DPPerLayerOptimizer
from opacus.optimizers.utils import params


class DPOptimizerWithStats(DPOptimizer):
    def __init__(
        self,
        optimizer: Optimizer,
        *,
        noise_multiplier: float,
        max_grad_norm: float,
        expected_batch_size: Optional[int],
        loss_reduction: str = "mean",
        generator=None,
        secure_mode: bool = False,
        clip_tracker=None,
        **kwargs,
    ):
        super().__init__(
            optimizer=optimizer,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            expected_batch_size=expected_batch_size,
            loss_reduction=loss_reduction,
            generator=generator,
            secure_mode=secure_mode,
            **kwargs,
        )
        self.clip_tracker = clip_tracker
        self._last_clip_factors = None

    def clip_and_accumulate(self):
        if len(self.grad_samples[0]) == 0:
            per_sample_clip_factor = torch.zeros(
                (0,), device=self.grad_samples[0].device
            )
        else:
            per_param_norms = [
                g.reshape(len(g), -1).norm(2, dim=-1) for g in self.grad_samples
            ]

            if per_param_norms:
                target_device = per_param_norms[0].device
                per_param_norms = [norm.to(target_device) for norm in per_param_norms]

            per_sample_norms = torch.stack(per_param_norms, dim=1).norm(2, dim=1)
            per_sample_clip_factor = (
                self.max_grad_norm / (per_sample_norms + 1e-6)
            ).clamp(max=1.0)

        self._last_clip_factors = per_sample_clip_factor.detach().clone()

        if self.clip_tracker is not None:
            self.clip_tracker.track_global_clip(self._last_clip_factors)

        for p in self.params:
            _check_processed_flag(p.grad_sample)
            grad_sample = self._get_flat_grad_sample(p)

            grad_sample = grad_sample.to(p.dtype)
            clip_factor_on_device = per_sample_clip_factor.to(grad_sample.device).to(
                p.dtype
            )
            grad = torch.einsum("i,i...", clip_factor_on_device, grad_sample)

            if p.summed_grad is not None:
                p.summed_grad += grad
            else:
                p.summed_grad = grad

            _mark_as_processed(p.grad_sample)

    def step(self, closure=None):
        result = super().step(closure)
        if self.clip_tracker is not None:
            self.clip_tracker.increment_batch()
        return result

    def get_last_clip_stats(self):
        if self._last_clip_factors is None:
            return None
        total = self._last_clip_factors.numel()
        clipped = (self._last_clip_factors < 1.0).sum().item()
        return {
            "total_samples": total,
            "clipped_samples": clipped,
            "clip_ratio": clipped / total if total > 0 else 0.0,
            "avg_clip_factor": self._last_clip_factors.mean().item(),
        }


class DPPerLayerOptimizerWithStats(DPPerLayerOptimizer):
    def __init__(
        self,
        optimizer: Optimizer,
        *,
        noise_multiplier: float,
        max_grad_norm: List[float],
        expected_batch_size: Optional[int],
        loss_reduction: str = "mean",
        generator=None,
        secure_mode: bool = False,
        clip_tracker=None,
        param_names: Optional[List[str]] = None,
        **kwargs,
    ):
        super().__init__(
            optimizer=optimizer,
            noise_multiplier=noise_multiplier,
            max_grad_norm=max_grad_norm,
            expected_batch_size=expected_batch_size,
            loss_reduction=loss_reduction,
            generator=generator,
            secure_mode=secure_mode,
            **kwargs,
        )
        self.clip_tracker = clip_tracker
        self._param_names = param_names
        self._last_clip_factors_per_layer = []

        if self.clip_tracker is not None and param_names:
            self.clip_tracker.set_layer_names(param_names)

    def clip_and_accumulate(self):
        self._last_clip_factors_per_layer = []

        for layer_idx, (p, max_grad_norm) in enumerate(zip(self.params, self.max_grad_norms)):
            _check_processed_flag(p.grad_sample)

            grad_sample = self._get_flat_grad_sample(p)
            per_sample_norms = grad_sample.norm(
                2, dim=tuple(range(1, grad_sample.ndim))
            )
            per_sample_clip_factor = (max_grad_norm / (per_sample_norms + 1e-6)).clamp(
                max=1.0
            )

            self._last_clip_factors_per_layer.append(per_sample_clip_factor.detach().clone())

            if self.clip_tracker is not None:
                layer_name = None
                if self._param_names and layer_idx < len(self._param_names):
                    layer_name = self._param_names[layer_idx]
                self.clip_tracker.track_clip(
                    per_sample_clip_factor,
                    layer_idx=layer_idx,
                    layer_name=layer_name,
                )

            grad = torch.einsum("i,i...", per_sample_clip_factor, grad_sample)

            if p.summed_grad is not None:
                p.summed_grad += grad
            else:
                p.summed_grad = grad

            _mark_as_processed(p.grad_sample)

    def step(self, closure=None):
        result = super().step(closure)
        if self.clip_tracker is not None:
            self.clip_tracker.increment_batch()
        return result

    def get_last_clip_stats(self):
        if not self._last_clip_factors_per_layer:
            return None

        stats = []
        for layer_idx, clip_factors in enumerate(self._last_clip_factors_per_layer):
            total = clip_factors.numel()
            clipped = (clip_factors < 1.0).sum().item()
            layer_name = None
            if self._param_names and layer_idx < len(self._param_names):
                layer_name = self._param_names[layer_idx]
            stats.append({
                "layer_idx": layer_idx,
                "layer_name": layer_name or f"layer_{layer_idx}",
                "total_samples": total,
                "clipped_samples": clipped,
                "clip_ratio": clipped / total if total > 0 else 0.0,
                "avg_clip_factor": clip_factors.mean().item(),
            })
        return stats
