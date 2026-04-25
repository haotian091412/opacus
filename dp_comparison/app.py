import os
import sys
import json
import threading
from flask import Flask, render_template, jsonify, request, Response
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from training_engine import run_comparison_training

app = Flask(__name__, template_folder="templates", static_folder="static")
CORS(app)

training_status = {
    "running": False,
    "progress": 0,
    "total": 0,
    "message": "",
    "result": None,
    "error": None,
}


def progress_callback(epoch, total, message):
    global training_status
    training_status["progress"] = epoch
    training_status["total"] = total
    training_status["message"] = message


def run_training_thread(config):
    global training_status
    try:
        training_status["running"] = True
        training_status["progress"] = 0
        training_status["total"] = config.get("epochs", 10)
        training_status["message"] = "初始化训练..."
        training_status["result"] = None
        training_status["error"] = None

        result = run_comparison_training(
            dataset_name=config.get("dataset", "mnist"),
            model_name=config.get("model", "cnn"),
            epochs=config.get("epochs", 10),
            batch_size=config.get("batch_size", 64),
            lr=config.get("lr", 0.1),
            sigma=config.get("sigma", 1.0),
            max_grad_norm=config.get("max_grad_norm", 1.0),
            delta=config.get("delta", 1e-5),
            device=config.get("device", "cpu"),
            progress_callback=progress_callback,
        )

        training_status["result"] = result
        training_status["message"] = "训练完成"

    except Exception as e:
        training_status["error"] = str(e)
        training_status["message"] = f"训练出错: {str(e)}"
    finally:
        training_status["running"] = False


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/config", methods=["GET"])
def get_config():
    return jsonify({
        "datasets": [
            {"value": "mnist", "label": "MNIST (手写数字)"},
            {"value": "cifar10", "label": "CIFAR-10 (图像分类)"},
        ],
        "models": [
            {"value": "cnn", "label": "CNN (卷积神经网络)"},
            {"value": "mlp", "label": "MLP (多层感知机)"},
        ],
        "default_config": {
            "dataset": "mnist",
            "model": "cnn",
            "epochs": 5,
            "batch_size": 64,
            "lr": 0.1,
            "sigma": 1.0,
            "max_grad_norm": 1.0,
            "delta": 1e-5,
            "device": "cpu",
        }
    })


@app.route("/api/train", methods=["POST"])
def start_training():
    global training_status

    if training_status["running"]:
        return jsonify({
            "success": False,
            "message": "已有训练任务正在运行"
        }), 400

    config = request.get_json() or {}

    thread = threading.Thread(target=run_training_thread, args=(config,))
    thread.daemon = True
    thread.start()

    return jsonify({
        "success": True,
        "message": "训练任务已启动"
    })


@app.route("/api/status", methods=["GET"])
def get_status():
    return jsonify({
        "running": training_status["running"],
        "progress": training_status["progress"],
        "total": training_status["total"],
        "message": training_status["message"],
        "has_result": training_status["result"] is not None,
        "error": training_status["error"],
    })


@app.route("/api/result", methods=["GET"])
def get_result():
    if training_status["result"] is None:
        return jsonify({
            "success": False,
            "message": "没有可用的训练结果"
        }), 404

    return jsonify({
        "success": True,
        "data": training_status["result"]
    })


@app.route("/api/stop", methods=["POST"])
def stop_training():
    global training_status
    training_status["running"] = False
    return jsonify({
        "success": True,
        "message": "已请求停止训练"
    })


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
