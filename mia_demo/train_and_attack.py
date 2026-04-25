#!/usr/bin/env python3
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from opacus import PrivacyEngine
from torchvision import datasets, transforms
from sklearn.metrics import roc_auc_score, roc_curve
import json
import os
import random

MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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

def get_confidences(model, device, data_loader):
    model.eval()
    confidences = []
    with torch.no_grad():
        for data, target in data_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            probs = F.softmax(output, dim=1)
            conf = probs[torch.arange(probs.shape[0]), target]
            confidences.extend(conf.cpu().numpy())
    return np.array(confidences)

def train_model(model, device, train_loader, optimizer, epochs, model_name="Model", privacy_engine=None, delta=1e-5):
    model.train()
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1, epochs + 1):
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
        
        train_acc = 100.0 * correct / total
        
        if privacy_engine is not None:
            epsilon = privacy_engine.accountant.get_epsilon(delta=delta)
            print(f"{model_name} Epoch {epoch}: Loss={np.mean(losses):.4f}, Train Acc={train_acc:.2f}%, ε={epsilon:.2f}")
        else:
            print(f"{model_name} Epoch {epoch}: Loss={np.mean(losses):.4f}, Train Acc={train_acc:.2f}%")

def test_model(model, device, test_loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target.view_as(pred)).sum().item()
    
    test_loss /= len(test_loader.dataset)
    accuracy = 100.0 * correct / len(test_loader.dataset)
    return accuracy, test_loss

def membership_inference_attack(member_conf, non_member_conf):
    labels = np.concatenate([np.ones(len(member_conf)), np.zeros(len(non_member_conf))])
    scores = np.concatenate([member_conf, non_member_conf])
    
    auc = roc_auc_score(labels, scores)
    fpr, tpr, thresholds = roc_curve(labels, scores)
    
    best_idx = np.argmax(tpr - fpr)
    best_threshold = thresholds[best_idx]
    best_accuracy = (tpr[best_idx] + (1 - fpr[best_idx])) / 2
    
    print(f"  Member confidence - Mean: {np.mean(member_conf):.4f}, Std: {np.std(member_conf):.4f}")
    print(f"  Non-member confidence - Mean: {np.mean(non_member_conf):.4f}, Std: {np.std(non_member_conf):.4f}")
    print(f"  AUC: {auc:.4f}")
    
    return {
        "auc": float(auc),
        "best_threshold": float(best_threshold),
        "best_accuracy": float(best_accuracy),
        "member_confidences": member_conf.tolist(),
        "non_member_confidences": non_member_conf.tolist(),
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist()
    }

def run_demo():
    set_seed(42)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    data_root = "../mnist"
    batch_size = 64
    epochs = 25
    lr = 0.05
    sigma = 1.2
    max_grad_norm = 1.0
    delta = 1e-5
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
    ])
    
    train_dataset = datasets.MNIST(data_root, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(data_root, train=False, transform=transform)
    
    train_size = 5000
    attack_size = 2500
    
    indices = torch.randperm(len(train_dataset))
    train_indices = indices[:train_size]
    attack_indices = indices[train_size:train_size + attack_size]
    
    print(f"\nDataset split:")
    print(f"  Training set size: {train_size}")
    print(f"  Attack non-member set size: {attack_size}")
    
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size,
        sampler=torch.utils.data.SubsetRandomSampler(train_indices),
        num_workers=0, pin_memory=True
    )
    
    attack_member_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size,
        sampler=torch.utils.data.SubsetRandomSampler(train_indices),
        num_workers=0, pin_memory=True
    )
    
    attack_non_member_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size,
        sampler=torch.utils.data.SubsetRandomSampler(attack_indices),
        num_workers=0, pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=1024, shuffle=True,
        num_workers=0, pin_memory=True
    )
    
    print("\n" + "="*60)
    print("Training regular model (without DP)")
    print("="*60)
    
    set_seed(42)
    regular_model = SampleConvNet().to(device)
    regular_optimizer = optim.SGD(regular_model.parameters(), lr=lr, momentum=0.9)
    
    train_model(regular_model, device, train_loader, regular_optimizer, epochs, "Regular")
    
    regular_acc, regular_loss = test_model(regular_model, device, test_loader)
    print(f"Regular model test accuracy: {regular_acc:.2f}%")
    
    print("\n" + "="*60)
    print("Training DP model (with Opacus)")
    print("="*60)
    
    set_seed(42)
    dp_model = SampleConvNet().to(device)
    dp_optimizer = optim.SGD(dp_model.parameters(), lr=lr, momentum=0.9)
    
    privacy_engine = PrivacyEngine(secure_mode=False)
    dp_model, dp_optimizer, dp_train_loader = privacy_engine.make_private(
        module=dp_model,
        optimizer=dp_optimizer,
        data_loader=train_loader,
        noise_multiplier=sigma,
        max_grad_norm=max_grad_norm,
    )
    
    train_model(dp_model, device, dp_train_loader, dp_optimizer, epochs, "DP", privacy_engine, delta)
    
    dp_acc, dp_loss = test_model(dp_model, device, test_loader)
    epsilon = privacy_engine.accountant.get_epsilon(delta=delta)
    print(f"DP model test accuracy: {dp_acc:.2f}%, ε={epsilon:.2f}")
    
    print("\n" + "="*60)
    print("Running Membership Inference Attack")
    print("="*60)
    
    print("\nCollecting confidences for regular model...")
    regular_member_conf = get_confidences(regular_model, device, attack_member_loader)
    regular_non_member_conf = get_confidences(regular_model, device, attack_non_member_loader)
    
    print("\nRegular Model Confidence Statistics:")
    regular_attack_results = membership_inference_attack(
        regular_member_conf, regular_non_member_conf
    )
    
    print("\nCollecting confidences for DP model...")
    dp_member_conf = get_confidences(dp_model, device, attack_member_loader)
    dp_non_member_conf = get_confidences(dp_model, device, attack_non_member_loader)
    
    print("\nDP Model Confidence Statistics:")
    dp_attack_results = membership_inference_attack(
        dp_member_conf, dp_non_member_conf
    )
    
    print("\n" + "="*60)
    print("FINAL ATTACK RESULTS")
    print("="*60)
    print(f"Regular Model - AUC: {regular_attack_results['auc']:.4f}")
    print(f"Regular Model - Best Accuracy: {regular_attack_results['best_accuracy']:.4f}")
    print(f"DP Model - AUC: {dp_attack_results['auc']:.4f}")
    print(f"DP Model - Best Accuracy: {dp_attack_results['best_accuracy']:.4f}")
    print(f"\nPrivacy Protection (AUC Reduction): {(regular_attack_results['auc'] - dp_attack_results['auc']):.4f}")
    
    if regular_attack_results['auc'] > dp_attack_results['auc'] + 0.05:
        print("\n✅ Success: Regular model is significantly more vulnerable to MIA!")
    else:
        print("\n⚠️ Note: The difference between models may be small. Consider increasing epochs or noise.")
    
    results = {
        "regular_model": {
            "test_accuracy": regular_acc,
            "attack_results": regular_attack_results
        },
        "dp_model": {
            "test_accuracy": dp_acc,
            "epsilon": float(epsilon),
            "attack_results": dp_attack_results
        },
        "metadata": {
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "sigma": sigma,
            "max_grad_norm": max_grad_norm,
            "delta": delta,
            "train_size": train_size,
            "attack_size": attack_size
        }
    }
    
    output_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(output_dir, "attack_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")
    
    regular_model_path = os.path.join(output_dir, "regular_model.pt")
    dp_model_path = os.path.join(output_dir, "dp_model.pt")
    torch.save(regular_model.state_dict(), regular_model_path)
    torch.save(dp_model.state_dict(), dp_model_path)
    print(f"Models saved to: {regular_model_path} and {dp_model_path}")
    
    return results

if __name__ == "__main__":
    run_demo()
