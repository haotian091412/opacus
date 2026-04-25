#!/usr/bin/env python3
"""
隐私训练 Dashboard 后端服务
使用 Flask + Flask-SocketIO 实现实时通信
"""

import json
import threading
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from flask import Flask, render_template
from flask_socketio import SocketIO, emit
from opacus import PrivacyEngine
from torchvision import datasets, transforms

app = Flask(__name__)
app.config['SECRET_KEY'] = 'privacy-dashboard-secret'
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading', logger=True, engineio_logger=False)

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


class TrainingState:
    def __init__(self):
        self.is_running = False
        self.should_stop = False
        self.epoch = 0
        self.step = 0
        self.step_metrics: List[Dict] = []
        self.epoch_metrics: List[Dict] = []
        self.lock = threading.Lock()
        
        self.config = {
            'batch_size': 64,
            'test_batch_size': 1024,
            'epochs': 10,
            'lr': 0.1,
            'noise_multiplier': 1.0,
            'max_grad_norm': 1.0,
            'delta': 1e-5,
            'device': 'cpu',
            'data_root': './data'
        }
        
        self.epsilon_warning_threshold = 10.0
        self.epsilon_danger_threshold = 30.0


training_state = TrainingState()


def get_data_loaders(config):
    train_loader = torch.utils.data.DataLoader(
        datasets.MNIST(
            config['data_root'],
            train=True,
            download=True,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
            ]),
        ),
        batch_size=config['batch_size'],
        num_workers=0,
        pin_memory=True,
    )
    
    test_loader = torch.utils.data.DataLoader(
        datasets.MNIST(
            config['data_root'],
            train=False,
            transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((MNIST_MEAN,), (MNIST_STD,)),
            ]),
        ),
        batch_size=config['test_batch_size'],
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    
    return train_loader, test_loader


def test_model(model, device, test_loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    test_loss = 0
    correct = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += criterion(output, target).item() * data.size(0)
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()

    test_loss /= len(test_loader.dataset)
    accuracy = 100.0 * correct / len(test_loader.dataset)
    
    return test_loss, accuracy


def broadcast_metrics(metrics: Dict, metric_type: str):
    print(f"[DEBUG] 广播 {metric_type} 指标: {metrics}")
    
    with training_state.lock:
        if metric_type == 'step':
            training_state.step_metrics.append(metrics.copy())
            if len(training_state.step_metrics) > 1000:
                training_state.step_metrics = training_state.step_metrics[-500:]
        elif metric_type == 'epoch':
            training_state.epoch_metrics.append(metrics.copy())
            if len(training_state.epoch_metrics) > 100:
                training_state.epoch_metrics = training_state.epoch_metrics[-50:]
    
    socketio.emit('metrics_update', {
        'type': metric_type,
        'data': metrics
    }, broadcast=True)
    
    print(f"[DEBUG] 已发送 {metric_type} 指标到客户端")


def check_epsilon_warning(epsilon: float) -> Optional[str]:
    if epsilon >= training_state.epsilon_danger_threshold:
        return 'danger'
    elif epsilon >= training_state.epsilon_warning_threshold:
        return 'warning'
    return None


def train_with_dp():
    config = training_state.config
    device = torch.device(config['device'])
    
    print("[训练] 开始准备数据...")
    train_loader, test_loader = get_data_loaders(config)
    print("[训练] 数据准备完成")
    
    model = SampleConvNet().to(device)
    optimizer = optim.SGD(model.parameters(), lr=config['lr'], momentum=0)
    
    privacy_engine = PrivacyEngine(secure_mode=False)
    model, optimizer, train_loader = privacy_engine.make_private(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        noise_multiplier=config['noise_multiplier'],
        max_grad_norm=config['max_grad_norm'],
    )
    
    criterion = nn.CrossEntropyLoss()
    
    print(f"[训练] 开始训练，共 {config['epochs']} 个 epoch")
    
    for epoch in range(1, config['epochs'] + 1):
        if training_state.should_stop:
            print("[训练] 收到停止信号")
            break
            
        training_state.epoch = epoch
        model.train()
        epoch_losses = []
        
        print(f"[训练] Epoch {epoch} 开始...")
        
        for batch_idx, (data, target) in enumerate(train_loader):
            if training_state.should_stop:
                break
                
            training_state.step += 1
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            loss_item = loss.item()
            epoch_losses.append(loss_item)
            
            epsilon = privacy_engine.accountant.get_epsilon(delta=config['delta'])
            warning_level = check_epsilon_warning(epsilon)
            
            step_metrics = {
                'step': training_state.step,
                'epoch': epoch,
                'loss': loss_item,
                'epsilon': float(epsilon),
                'delta': config['delta'],
                'warning_level': warning_level
            }
            broadcast_metrics(step_metrics, 'step')
            
            socketio.sleep(0.02)
        
        avg_loss = np.mean(epoch_losses)
        print(f"[训练] Epoch {epoch} 训练完成，平均 Loss: {avg_loss:.4f}")
        
        print(f"[训练] Epoch {epoch} 开始测试...")
        test_loss, accuracy = test_model(model, device, test_loader)
        print(f"[训练] Epoch {epoch} 测试完成，Accuracy: {accuracy:.2f}%")
        
        epsilon = privacy_engine.accountant.get_epsilon(delta=config['delta'])
        warning_level = check_epsilon_warning(epsilon)
        
        epoch_metrics = {
            'epoch': epoch,
            'avg_loss': float(avg_loss),
            'test_loss': float(test_loss),
            'accuracy': float(accuracy),
            'epsilon': float(epsilon),
            'delta': config['delta'],
            'warning_level': warning_level
        }
        broadcast_metrics(epoch_metrics, 'epoch')
    
    training_state.is_running = False
    training_state.should_stop = False
    print("[训练] 训练完成！")
    socketio.emit('training_complete', broadcast=True)


@app.route('/')
def index():
    return render_template('index.html')


@socketio.on('connect')
def handle_connect():
    print("[WebSocket] 客户端已连接")
    emit('connected', {
        'config': training_state.config,
        'step_metrics': training_state.step_metrics,
        'epoch_metrics': training_state.epoch_metrics,
        'is_running': training_state.is_running
    })


@socketio.on('disconnect')
def handle_disconnect():
    print("[WebSocket] 客户端已断开")


@socketio.on('start_training')
def handle_start_training(config_update=None):
    print(f"[WebSocket] 收到开始训练请求, config_update: {config_update}")
    
    if training_state.is_running:
        emit('error', {'message': 'Training is already running'})
        return
    
    if config_update:
        training_state.config.update(config_update)
    
    training_state.is_running = True
    training_state.should_stop = False
    training_state.step = 0
    training_state.epoch = 0
    
    with training_state.lock:
        training_state.step_metrics = []
        training_state.epoch_metrics = []
    
    print("[WebSocket] 广播 training_started 事件")
    socketio.emit('training_started', {'config': training_state.config}, broadcast=True)
    
    print("[WebSocket] 启动训练线程")
    socketio.start_background_task(train_with_dp)


@socketio.on('stop_training')
def handle_stop_training():
    print("[WebSocket] 收到停止训练请求")
    
    if training_state.is_running:
        training_state.should_stop = True
        emit('training_stopping')
    else:
        emit('error', {'message': 'Training is not running'})


@socketio.on('update_config')
def handle_update_config(config_update):
    if training_state.is_running:
        emit('error', {'message': 'Cannot update config while training is running'})
        return
    
    training_state.config.update(config_update)
    emit('config_updated', {'config': training_state.config})


@socketio.on('get_metrics')
def handle_get_metrics(metric_type='all'):
    response = {}
    if metric_type in ['step', 'all']:
        response['step_metrics'] = training_state.step_metrics
    if metric_type in ['epoch', 'all']:
        response['epoch_metrics'] = training_state.epoch_metrics
    emit('metrics_data', response)


if __name__ == '__main__':
    print("=" * 60)
    print("隐私训练 Dashboard 后端服务")
    print("=" * 60)
    print(f"服务地址: http://localhost:8080")
    print("请确保已安装依赖: pip install flask flask-socketio opacus torch torchvision")
    print("=" * 60)
    socketio.run(app, host='0.0.0.0', port=8080, debug=False, use_reloader=False)
