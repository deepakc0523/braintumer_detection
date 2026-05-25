import os
import io
import json
import threading
from flask import Flask, request, jsonify, render_template, send_from_directory
from utils import get_prediction_and_cam
from train import train_model

app = Flask(__name__, template_folder="templates", static_folder="static")

# Directory setup
os.makedirs("uploads", exist_ok=True)
os.makedirs("static/css", exist_ok=True)
os.makedirs("static/js", exist_ok=True)

# Global variable to track training progress
training_status = {
    "status": "idle",  # idle, training, completed, error
    "epoch": 0,
    "total_epochs": 10,
    "current_train_loss": 0.0,
    "current_train_acc": 0.0,
    "current_val_loss": 0.0,
    "current_val_acc": 0.0,
    "message": "Model not trained yet."
}

def run_training_thread(epochs=10):
    global training_status
    try:
        training_status["status"] = "training"
        training_status["total_epochs"] = epochs
        training_status["epoch"] = 0
        training_status["message"] = "Initializing training dataset..."
        
        # Check if dataset exists, if not generate it
        if not os.path.exists("dataset"):
            from dataset_helper import setup_dataset
            setup_dataset()
            
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader
        from torchvision import datasets, transforms
        from model import get_model
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        
        train_dataset = datasets.ImageFolder(root="dataset/Training", transform=transform)
        test_dataset = datasets.ImageFolder(root="dataset/Testing", transform=transform)
        
        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)
        
        model = get_model(num_classes=4).to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        
        history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": []
        }
        
        best_val_acc = 0.0
        
        for epoch in range(epochs):
            training_status["epoch"] = epoch + 1
            training_status["message"] = f"Epoch {epoch+1}/{epochs}: Training model weights..."
            
            model.train()
            running_loss = 0.0
            correct_train = 0
            total_train = 0
            
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                running_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)
                total_train += labels.size(0)
                correct_train += (predicted == labels).sum().item()
                
            epoch_train_loss = running_loss / len(train_loader.dataset)
            epoch_train_acc = correct_train / total_train
            
            # Validation
            model.eval()
            running_val_loss = 0.0
            correct_val = 0
            total_val = 0
            
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                    running_val_loss += loss.item() * images.size(0)
                    _, predicted = torch.max(outputs, 1)
                    total_val += labels.size(0)
                    correct_val += (predicted == labels).sum().item()
                    
            epoch_val_loss = running_val_loss / len(test_loader.dataset)
            epoch_val_acc = correct_val / total_val
            
            # Update live stats
            training_status["current_train_loss"] = epoch_train_loss
            training_status["current_train_acc"] = epoch_train_acc
            training_status["current_val_loss"] = epoch_val_loss
            training_status["current_val_acc"] = epoch_val_acc
            
            history["train_loss"].append(epoch_train_loss)
            history["train_acc"].append(epoch_train_acc)
            history["val_loss"].append(epoch_val_loss)
            history["val_acc"].append(epoch_val_acc)
            
            # Save checkpoint
            if epoch_val_acc > best_val_acc:
                best_val_acc = epoch_val_acc
                torch.save(model.state_dict(), "best_model.pth")
                
        # Save final history log
        with open("training_history.json", "w") as f:
            json.dump(history, f, indent=4)
            
        class_mapping = {i: c for i, c in enumerate(train_dataset.classes)}
        with open("class_mapping.json", "w") as f:
            json.dump(class_mapping, f, indent=4)
            
        training_status["status"] = "completed"
        training_status["message"] = "Model training completed successfully! Weights saved."
    except Exception as e:
        training_status["status"] = "error"
        training_status["message"] = f"Training failed: {str(e)}"
        print("Training error:", e)

# Routes
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
        
    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400
        
    try:
        image_bytes = file.read()
        result = get_prediction_and_cam(image_bytes)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route("/api/train", methods=["POST"])
def trigger_train():
    global training_status
    if training_status["status"] == "training":
        return jsonify({"error": "Model is already training"}), 400
        
    # Start background training thread
    epochs = request.json.get("epochs", 10) if request.json else 10
    thread = threading.Thread(target=run_training_thread, args=(epochs,))
    thread.daemon = True
    thread.start()
    
    return jsonify({"message": "Training started in background..."})

@app.route("/api/train_status", methods=["GET"])
def get_train_status():
    global training_status
    # Check if a training run has previously completed and training_history.json exists
    if training_status["status"] == "idle" and os.path.exists("training_history.json"):
        try:
            with open("training_history.json", "r") as f:
                history = json.load(f)
            return jsonify({
                "status": "completed",
                "epoch": len(history["train_loss"]),
                "total_epochs": len(history["train_loss"]),
                "current_train_loss": history["train_loss"][-1],
                "current_train_acc": history["train_acc"][-1],
                "current_val_loss": history["val_loss"][-1],
                "current_val_acc": history["val_acc"][-1],
                "message": "Model weights loaded successfully.",
                "history": history
            })
        except Exception:
            pass
            
    # Include history details if available
    response = training_status.copy()
    if os.path.exists("training_history.json"):
        try:
            with open("training_history.json", "r") as f:
                response["history"] = json.load(f)
        except Exception:
            pass
    return jsonify(response)

@app.route("/api/sample_scans", methods=["GET"])
def get_sample_scans():
    # Helper endpoint to load sample base64 images to UI so users don't have to look for MRI scans
    from dataset_helper import create_synthetic_mri
    import base64
    
    samples = []
    classes = ["glioma", "meningioma", "pituitary", "notumor"]
    
    for c in classes:
        img = create_synthetic_mri(c)
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG")
        img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
        samples.append({
            "label": c.capitalize(),
            "class": c,
            "image": f"data:image/jpeg;base64,{img_str}"
        })
        
    return jsonify(samples)

if __name__ == "__main__":
    app.run(port=5000, debug=True)

