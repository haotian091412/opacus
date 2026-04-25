#!/usr/bin/env python3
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

"""
MNIST training with gradient clip statistics tracking for 3D visualization.
"""

import argparse
import json
import os
from typing import List, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from opacus import PrivacyEngine
from opacus.optimizers.optimizer_with_stats import (
    DPOptimizerWithStats,
    DPPerLayerOptimizerWithStats,
)
from opacus.utils.clip_stats import GradientClipTracker
from torchvision import datasets, transforms
from tqdm import tqdm


MNIST_MEAN = 0.1307
MNIST_STD = 0.3081


class SampleConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 8, 2, padding=3)
        self.conv2 = nn.Conv2d(16, 32, 4, 2)
        self.fc1 = nn.Linear(32 * 4 * 4, 32)
        self.fc2 = nn.Linear(32, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 1)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2, 1)
        x = x.view(-1, 32 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

    def name(self):
        return "SampleConvNet"


def get_param_names(model: nn.Module) -> List[str]:
    names = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            names.append(name)
    return names


def train(args, model, device, train_loader, optimizer, privacy_engine, epoch, clip_tracker):
    model.train()
    criterion = nn.CrossEntropyLoss()
    losses = []
    
    if clip_tracker:
        clip_tracker.start_epoch()

    for batch_idx, (data, target) in enumerate(tqdm(train_loader)):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

        if batch_idx % args.log_interval == 0 and clip_tracker:
            stats = optimizer.get_last_clip_stats()
            if stats:
                if isinstance(stats, list):
                    for s in stats:
                        print(f"  Layer {s['layer_name']}: clip_ratio={s['clip_ratio']:.4f}")
                else:
                    print(f"  Global: clip_ratio={stats['clip_ratio']:.4f}")

    if not args.disable_dp and privacy_engine:
        epsilon = privacy_engine.accountant.get_epsilon(delta=args.delta)
        print(
            f"Train Epoch: {epoch} \t"
            f"Loss: {np.mean(losses):.6f} "
            f"(ε = {epsilon:.2f}, δ = {args.delta})"
        )
    else:
        print(f"Train Epoch: {epoch} \t Loss: {np.mean(losses):.6f}")


def test(model, device, test_loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in tqdm(test_loader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)

    print(
        "\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.2f}%)\n".format(
            test_loss,
            correct,
            len(test_loader.dataset),
            100.0 * correct / len(test_loader.dataset),
        )
    )
    return correct / len(test_loader.dataset)


def create_optimizer_with_stats(
    args,
    model: nn.Module,
    base_optimizer,
    param_names: List[str],
    clip_tracker: GradientClipTracker,
):
    if args.per_layer_clipping:
        max_grad_norms = [args.max_per_sample_grad_norm for _ in param_names]
        optimizer = DPPerLayerOptimizerWithStats(
            base_optimizer,
            noise_multiplier=args.sigma,
            max_grad_norm=max_grad_norms,
            expected_batch_size=args.batch_size,
            clip_tracker=clip_tracker,
            param_names=param_names,
        )
    else:
        optimizer = DPOptimizerWithStats(
            base_optimizer,
            noise_multiplier=args.sigma,
            max_grad_norm=args.max_per_sample_grad_norm,
            expected_batch_size=args.batch_size,
            clip_tracker=clip_tracker,
        )
    return optimizer


def main():
    parser = argparse.ArgumentParser(
        description="Opacus MNIST Example with Clip Statistics",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-b", "--batch-size", type=int, default=64, metavar="B", help="Batch size"
    )
    parser.add_argument(
        "--test-batch-size", type=int, default=1024, metavar="TB", help="Test batch size"
    )
    parser.add_argument(
        "-n", "--epochs", type=int, default=3, metavar="N", help="Number of epochs to train"
    )
    parser.add_argument("--lr", type=float, default=0.1, metavar="LR", help="Learning rate")
    parser.add_argument("--sigma", type=float, default=1.0, metavar="S", help="Noise multiplier")
    parser.add_argument(
        "-c", "--max-per-sample-grad_norm", type=float, default=0.5, metavar="C",
        help="Clip per-sample gradients to this norm"
    )
    parser.add_argument("--delta", type=float, default=1e-5, metavar="D", help="Target delta")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    parser.add_argument("--disable-dp", action="store_true", default=False, help="Disable DP")
    parser.add_argument(
        "--per-layer-clipping", action="store_true", default=True,
        help="Track per-layer clipping statistics"
    )
    parser.add_argument("--secure-rng", action="store_true", default=False, help="Enable Secure RNG")
    parser.add_argument("--data-root", type=str, default="../mnist", help="MNIST data root")
    parser.add_argument(
        "--output-dir", type=str, default="./clip_stats_output",
        help="Output directory for statistics"
    )
    parser.add_argument(
        "--log-interval", type=int, default=10, metavar="N",
        help="How many batches to wait before logging training status"
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    os.makedirs(args.output_dir, exist_ok=True)

    train_loader = torch.utils.data.DataLoader(
        datasets.MNIST(
            args.data_root,
            train=True,
            download=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
            ]),
        ),
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=True,
    )
    test_loader = torch.utils.data.DataLoader(
        datasets.MNIST(
            args.data_root,
            train=False,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
            ]),
        ),
        batch_size=args.test_batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    model = SampleConvNet().to(device)
    param_names = get_param_names(model)
    print(f"Model parameters ({len(param_names)}):")
    for i, name in enumerate(param_names):
        print(f"  {i}: {name}")

    clip_tracker = GradientClipTracker(track_per_layer=args.per_layer_clipping)
    base_optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0)

    if not args.disable_dp:
        privacy_engine = PrivacyEngine(secure_mode=args.secure_rng)
        
        optimizer = create_optimizer_with_stats(
            args, model, base_optimizer, param_names, clip_tracker
        )
        
        model, optimizer, train_loader = privacy_engine.make_private(
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            noise_multiplier=args.sigma,
            max_grad_norm=args.max_per_sample_grad_norm,
            poisson_sampling=False,
        )
        
        if isinstance(optimizer, DPPerLayerOptimizerWithStats):
            optimizer.clip_tracker = clip_tracker
            optimizer._param_names = param_names
            clip_tracker.set_layer_names(param_names)
        elif isinstance(optimizer, DPOptimizerWithStats):
            optimizer.clip_tracker = clip_tracker
    else:
        privacy_engine = None
        optimizer = base_optimizer

    print("Starting training with clip statistics tracking...")
    for epoch in range(1, args.epochs + 1):
        train(args, model, device, train_loader, optimizer, privacy_engine, epoch, clip_tracker)
        test(model, device, test_loader)

    output_path = os.path.join(args.output_dir, "clip_stats.json")
    clip_tracker.save_to_json(output_path)
    print(f"\nClip statistics saved to: {output_path}")

    grid_data = clip_tracker.get_3d_grid_data()
    print("\n3D Grid Data Summary:")
    print(f"  Total batches: {grid_data['metadata']['total_batches']}")
    print(f"  Total layers: {grid_data['metadata']['total_layers']}")
    print(f"  Total epochs: {grid_data['metadata']['total_epochs']}")
    print(f"  Avg clip ratio: {grid_data['metadata']['avg_clip_ratio']:.4f}")
    print(f"  Max clip ratio: {grid_data['metadata']['max_clip_ratio']:.4f}")
    print(f"  Layers: {grid_data['layers']}")

    return clip_tracker


if __name__ == "__main__":
    main()
