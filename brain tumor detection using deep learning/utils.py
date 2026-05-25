import os
import io
import base64
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import cv2
from model import get_model

# Grad-CAM class for feature and gradient hook mapping
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model.eval()
        self.target_layer = target_layer
        self.gradients = None
        self.features = None
        
        # Register hooks
        self.target_layer.register_forward_hook(self.save_feature)
        self.target_layer.register_backward_hook(self.save_gradient)
        
    def save_feature(self, module, input, output):
        self.features = output
        
    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def generate(self, input_tensor, class_idx):
        # Forward pass
        output = self.model(input_tensor)
        
        # Zero gradients
        self.model.zero_grad()
        
        # Target class score
        score = output[0, class_idx]
        
        # Backward pass
        score.backward()
        
        # Get hooks data
        gradients = self.gradients.cpu().data.numpy()[0]
        features = self.features.cpu().data.numpy()[0]
        
        # Compute weights as global average of gradients
        weights = np.mean(gradients, axis=(1, 2))
        
        # Compute weighted activation map
        heatmap = np.zeros(features.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            heatmap += w * features[i]
            
        # Apply ReLU to keep positive activations
        heatmap = np.maximum(heatmap, 0)
        
        # Normalize between 0 and 1
        if np.max(heatmap) > 0:
            heatmap = heatmap / np.max(heatmap)
            
        # Resize to input tensor dimensions (128, 128)
        heatmap = cv2.resize(heatmap, (128, 128))
        return heatmap, output

def load_inference_model():
    model = get_model(num_classes=4)
    model_path = "best_model.pth"
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
        print(f"Loaded trained model weights from '{model_path}'")
        is_trained = True
    else:
        print("WARNING: 'best_model.pth' not found. Using untrained model for inference.")
        is_trained = False
        
    model.eval()
    return model, is_trained

def preprocess_image(image_bytes):
    # Load image from bytes
    image = Image.open(io.BytesIO(image_bytes)).convert('L') # Convert to grayscale
    image = image.resize((128, 128))
    
    # Convert to NumPy array
    img_array = np.array(image, dtype=np.uint8)
    
    # Process for PyTorch
    tensor = torch.from_numpy(img_array).float() / 255.0
    tensor = (tensor - 0.5) / 0.5 # Normalise like training
    tensor = tensor.unsqueeze(0).unsqueeze(0) # [1, 1, 128, 128]
    
    return tensor, img_array

def get_prediction_and_cam(image_bytes):
    model, is_trained = load_inference_model()
    tensor, original_gray = preprocess_image(image_bytes)
    
    # Target last conv layer (conv3)
    target_layer = model.conv3
    cam = GradCAM(model, target_layer)
    
    # Set model to train mode/track gradients for backward pass
    model.eval()
    for param in model.parameters():
        param.requires_grad = True
        
    # Get predictions & classes
    classes = ["glioma", "meningioma", "pituitary", "notumor"]
    
    # Generate heatmap for the top class prediction first
    outputs = model(tensor)
    probabilities = F.softmax(outputs, dim=1).detach().numpy()[0]
    top_class_idx = np.argmax(probabilities)
    
    # Now generate the actual heatmap
    heatmap, _ = cam.generate(tensor, top_class_idx)
    
    # Create RGB representations for Grad-CAM overlay
    original_rgb = cv2.cvtColor(original_gray, cv2.COLOR_GRAY2RGB)
    
    # Generate Heatmap Color Map
    heatmap_colored = np.uint8(255 * heatmap)
    heatmap_colored = cv2.applyColorMap(heatmap_colored, cv2.COLORMAP_JET)
    
    # Superimpose heatmap onto original image
    # Note: Heatmap has red where model is highly focused. Blending it 40% heatmap, 60% original image
    overlay = cv2.addWeighted(original_rgb, 0.6, heatmap_colored, 0.4, 0)
    
    # Save images to Base64 to return via Flask
    _, buffer_orig = cv2.imencode('.jpg', original_rgb)
    base64_orig = base64.b64encode(buffer_orig).decode('utf-8')
    
    _, buffer_overlay = cv2.imencode('.jpg', overlay)
    base64_overlay = base64.b64encode(buffer_overlay).decode('utf-8')
    
    predictions = [
        {"class": classes[i], "probability": float(probabilities[i])}
        for i in range(len(classes))
    ]
    # Sort predictions by probability descending
    predictions = sorted(predictions, key=lambda x: x["probability"], reverse=True)
    
    return {
        "predictions": predictions,
        "original_img": f"data:image/jpeg;base64,{base64_orig}",
        "overlay_img": f"data:image/jpeg;base64,{base64_overlay}",
        "is_trained": is_trained
    }
