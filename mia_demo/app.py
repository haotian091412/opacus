#!/usr/bin/env python3
from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
import json
import os
import subprocess
import sys
import threading

app = Flask(__name__, static_folder='static')
CORS(app)

RESULTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'attack_results.json')
TRAIN_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train_and_attack.py')
PYTHON_EXEC = sys.executable

is_training = False
training_status = "idle"
training_output = []

def run_training():
    global is_training, training_status, training_output
    is_training = True
    training_status = "running"
    training_output = []
    
    try:
        process = subprocess.Popen(
            [PYTHON_EXEC, TRAIN_SCRIPT],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1
        )
        
        for line in process.stdout:
            training_output.append(line.rstrip())
            print(line, end='')
        
        process.wait()
        
        if process.returncode == 0:
            training_status = "completed"
        else:
            training_status = "error"
            
    except Exception as e:
        training_status = "error"
        training_output.append(f"Error: {str(e)}")
    finally:
        is_training = False

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/results')
def get_results():
    if not os.path.exists(RESULTS_FILE):
        return jsonify({
            "error": "No results found. Please run the training first.",
            "has_results": False
        })
    
    with open(RESULTS_FILE, 'r') as f:
        results = json.load(f)
    
    return jsonify({
        "has_results": True,
        "results": results
    })

@app.route('/api/train', methods=['POST'])
def start_training():
    global is_training, training_status
    
    if is_training:
        return jsonify({
            "success": False,
            "message": "Training is already in progress"
        })
    
    thread = threading.Thread(target=run_training)
    thread.start()
    
    return jsonify({
        "success": True,
        "message": "Training started"
    })

@app.route('/api/status')
def get_status():
    return jsonify({
        "is_training": is_training,
        "status": training_status,
        "output": training_output[-20:] if training_output else []
    })

@app.route('/<path:path>')
def static_files(path):
    return send_from_directory(app.static_folder, path)

if __name__ == '__main__':
    print("="*60)
    print("Membership Inference Attack Demo Server")
    print("="*60)
    print(f"Python executable: {PYTHON_EXEC}")
    print(f"Results file: {RESULTS_FILE}")
    print(f"Train script: {TRAIN_SCRIPT}")
    print(f"Static folder: {app.static_folder}")
    print("\nStarting server on http://localhost:9090")
    print("="*60)
    
    app.run(debug=False, host='0.0.0.0', port=9090)
