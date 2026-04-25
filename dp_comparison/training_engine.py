import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from opacus import PrivacyEngine
from torchvision import datasets, transforms

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


class SimpleCNN(nn.Module):
    def __init__(self, input_channels=1, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 16, 8, 2, padding=3)
        self.conv2 = nn.Conv2d(16, 32, 4, 2)
        if input_channels == 1:
            self.fc1 = nn.Linear(32 * 4 * 4, 32)
        else:
            self.fc1 = nn.Linear(32 * 6 * 6, 32)
        self.fc2 = nn.Linear(32, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 1)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2, 1)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class SimpleMLP(nn.Module):
    def __init__(self, input_size=784, hidden_size=256, num_classes=10):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 128)
        self.fc3 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def get_data_loaders(dataset_name, batch_size, test_batch_size, data_root="./data"):
    if dataset_name == "mnist":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
        ])
        train_dataset = datasets.MNIST(
            data_root, train=True, download=True, transform=transform
        )
        test_dataset = datasets.MNIST(
            data_root, train=False, transform=transform
        )
    elif dataset_name == "cifar10":
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
        train_dataset = datasets.CIFAR10(
            data_root, train=True, download=True, transform=transform
        )
        test_dataset = datasets.CIFAR10(
            data_root, train=False, transform=transform
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    return train_loader, test_loader


def get_model(model_name, dataset_name):
    if dataset_name == "mnist":
        input_channels = 1
        input_size = 784
    elif dataset_name == "cifar10":
        input_channels = 3
        input_size = 3072
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    if model_name == "cnn":
        return SimpleCNN(input_channels=input_channels, num_classes=10)
    elif model_name == "mlp":
        return SimpleMLP(input_size=input_size, hidden_size=256, num_classes=10)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def train_epoch(model, device, train_loader, optimizer, criterion, privacy_engine=None, delta=1e-5):
    model.train()
    losses = []
    correct = 0
    total = 0

    for data, target in train_loader:
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())
        pred = output.argmax(dim=1)
        correct += pred.eq(target.view_as(pred)).sum().item()
        total += target.size(0)

    avg_loss = np.mean(losses)
    accuracy = correct / total if total > 0 else 0.0

    epsilon = None
    if privacy_engine is not None:
        try:
            epsilon = privacy_engine.accountant.get_epsilon(delta=delta)
        except Exception:
            epsilon = None

    return avg_loss, accuracy, epsilon


def test(model, device, test_loader, criterion):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item() * data.size(0)
            pred = output.argmax(dim=1)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)

    test_loss /= total
    accuracy = correct / total if total > 0 else 0.0

    return test_loss, accuracy


def run_comparison_training(
    dataset_name="mnist",
    model_name="cnn",
    epochs=10,
    batch_size=64,
    test_batch_size=1024,
    lr=0.1,
    sigma=1.0,
    max_grad_norm=1.0,
    delta=1e-5,
    device="cpu",
    progress_callback=None,
):
    device = torch.device(device)

    train_loader, test_loader = get_data_loaders(
        dataset_name, batch_size, test_batch_size
    )

    torch.manual_seed(42)
    np.random.seed(42)

    model_vanilla = get_model(model_name, dataset_name).to(device)
    model_dp = get_model(model_name, dataset_name).to(device)

    model_dp.load_state_dict(model_vanilla.state_dict())

    optimizer_vanilla = optim.SGD(model_vanilla.parameters(), lr=lr, momentum=0)
    optimizer_dp = optim.SGD(model_dp.parameters(), lr=lr, momentum=0)

    privacy_engine = PrivacyEngine(secure_mode=False)
    model_dp, optimizer_dp, train_loader_dp = privacy_engine.make_private(
        module=model_dp,
        optimizer=optimizer_dp,
        data_loader=train_loader,
        noise_multiplier=sigma,
        max_grad_norm=max_grad_norm,
    )

    criterion = nn.CrossEntropyLoss()

    vanilla_history = {
        "train_loss": [],
        "train_accuracy": [],
        "test_loss": [],
        "test_accuracy": [],
        "epoch_times": [],
    }

    dp_history = {
        "train_loss": [],
        "train_accuracy": [],
        "test_loss": [],
        "test_accuracy": [],
        "epoch_times": [],
        "epsilon": [],
    }

    for epoch in range(1, epochs + 1):
        if progress_callback:
            progress_callback(epoch, epochs, "正在训练...")

        start_time = time.time()
        vanilla_train_loss, vanilla_train_acc, _ = train_epoch(
            model_vanilla, device, train_loader, optimizer_vanilla, criterion
        )
        vanilla_test_loss, vanilla_test_acc = test(
            model_vanilla, device, test_loader, criterion
        )
        vanilla_epoch_time = time.time() - start_time

        vanilla_history["train_loss"].append(vanilla_train_loss)
        vanilla_history["train_accuracy"].append(vanilla_train_acc)
        vanilla_history["test_loss"].append(vanilla_test_loss)
        vanilla_history["test_accuracy"].append(vanilla_test_acc)
        vanilla_history["epoch_times"].append(vanilla_epoch_time)

        start_time = time.time()
        dp_train_loss, dp_train_acc, epsilon = train_epoch(
            model_dp, device, train_loader_dp, optimizer_dp, criterion,
            privacy_engine, delta
        )
        dp_test_loss, dp_test_acc = test(
            model_dp, device, test_loader, criterion
        )
        dp_epoch_time = time.time() - start_time

        dp_history["train_loss"].append(dp_train_loss)
        dp_history["train_accuracy"].append(dp_train_acc)
        dp_history["test_loss"].append(dp_test_loss)
        dp_history["test_accuracy"].append(dp_test_acc)
        dp_history["epoch_times"].append(dp_epoch_time)
        dp_history["epsilon"].append(epsilon if epsilon else 0.0)

        print(f"Epoch {epoch}/{epochs}")
        print(f"  Vanilla: Train Loss: {vanilla_train_loss:.4f}, Train Acc: {vanilla_train_acc:.4f}, "
              f"Test Loss: {vanilla_test_loss:.4f}, Test Acc: {vanilla_test_acc:.4f}")
        print(f"  DP: Train Loss: {dp_train_loss:.4f}, Train Acc: {dp_train_acc:.4f}, "
              f"Test Loss: {dp_test_loss:.4f}, Test Acc: {dp_test_acc:.4f}, ε: {epsilon:.4f}")

    if progress_callback:
        progress_callback(epochs, epochs, "训练完成")

    total_vanilla_time = sum(vanilla_history["epoch_times"])
    total_dp_time = sum(dp_history["epoch_times"])

    final_vanilla_acc = vanilla_history["test_accuracy"][-1]
    final_dp_acc = dp_history["test_accuracy"][-1]
    final_epsilon = dp_history["epsilon"][-1]

    summary = {
        "total_time_vanilla": total_vanilla_time,
        "total_time_dp": total_dp_time,
        "final_accuracy_vanilla": final_vanilla_acc,
        "final_accuracy_dp": final_dp_acc,
        "accuracy_drop": final_vanilla_acc - final_dp_acc,
        "accuracy_drop_percent": (final_vanilla_acc - final_dp_acc) / final_vanilla_acc * 100,
        "final_epsilon": final_epsilon,
        "delta": delta,
        "time_ratio": total_dp_time / total_vanilla_time,
    }

    return {
        "vanilla": vanilla_history,
        "dp": dp_history,
        "summary": summary,
        "config": {
            "dataset": dataset_name,
            "model": model_name,
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "sigma": sigma,
            "max_grad_norm": max_grad_norm,
            "delta": delta,
        },
    }
