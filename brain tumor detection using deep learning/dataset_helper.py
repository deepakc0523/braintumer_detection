import os
import random
import numpy as np
import cv2
from PIL import Image, ImageDraw

def create_synthetic_mri(category, img_size=128):
    # Create black background
    img = Image.new("L", (img_size, img_size), 0)
    draw = ImageDraw.Draw(img)
    
    # Draw skull (outer boundary)
    center_x, center_y = img_size // 2, img_size // 2
    r_x, r_y = int(img_size * 0.4), int(img_size * 0.45)
    draw.ellipse([center_x - r_x, center_y - r_y, center_x + r_x, center_y + r_y], fill=30, outline=180, width=2)
    
    # Draw brain matter (softer gray structure inside)
    brain_rx, brain_ry = int(r_x * 0.9), int(r_y * 0.9)
    draw.ellipse([center_x - brain_rx, center_y - brain_ry, center_x + brain_rx, center_y + brain_ry], fill=60)
    
    # Draw ventricles (butterfly-like dark structures in the center)
    v_w, v_h = int(img_size * 0.08), int(img_size * 0.15)
    draw.ellipse([center_x - v_w - 5, center_y - v_h//2, center_x - 5, center_y + v_h//2], fill=15)
    draw.ellipse([center_x + 5, center_y - v_h//2, center_x + v_w + 5, center_y + v_h//2], fill=15)
    
    # Convert to numpy array for noise and blur effects
    arr = np.array(img, dtype=np.uint8)
    
    # Add random brain folds (sulci/gyri) using lines
    for _ in range(12):
        x1 = random.randint(center_x - brain_rx + 10, center_x + brain_rx - 10)
        y1 = random.randint(center_y - brain_ry + 10, center_y + brain_ry - 10)
        x2 = x1 + random.randint(-15, 15)
        y2 = y1 + random.randint(-15, 15)
        cv2.line(arr, (x1, y1), (x2, y2), 40, thickness=random.randint(1, 2))

    # Re-convert to PIL to draw tumors cleanly
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    
    # Draw tumor based on category
    if category != "notumor":
        tumor_color = random.randint(190, 245)
        if category == "glioma":
            # Gliomas are fuzzy, irregular, located anywhere in brain
            t_x = random.randint(center_x - brain_rx // 2, center_x + brain_rx // 2)
            t_y = random.randint(center_y - brain_ry // 2, center_y + brain_ry // 2)
            t_r = random.randint(8, 16)
            # Create irregular shape using overlapping circles
            for _ in range(5):
                dx = random.randint(-5, 5)
                dy = random.randint(-5, 5)
                dr = random.randint(-3, 3)
                draw.ellipse([t_x + dx - (t_r + dr), t_y + dy - (t_r + dr), t_x + dx + (t_r + dr), t_y + dy + (t_r + dr)], fill=tumor_color)
                
        elif category == "meningioma":
            # Meningiomas are attached to the meninges (edge of the brain)
            angle = random.uniform(0, 2 * np.pi)
            # Position at the inner border of skull
            t_x = int(center_x + brain_rx * 0.8 * np.cos(angle))
            t_y = int(center_y + brain_ry * 0.8 * np.sin(angle))
            t_r = random.randint(7, 12)
            draw.ellipse([t_x - t_r, t_y - t_r, t_x + t_r, t_y + t_r], fill=tumor_color)
            
        elif category == "pituitary":
            # Pituitary tumors are strictly at the bottom center / sella turcica region
            t_x = center_x
            t_y = center_y + int(brain_ry * 0.6)
            t_r = random.randint(6, 12)
            draw.ellipse([t_x - t_r, t_y - t_r, t_x + t_r, t_y + t_r], fill=tumor_color)
            
    # Final image processing (add Gaussian blur to simulate MRI slice acquisition and Gaussian noise)
    arr = np.array(img, dtype=np.float32)
    arr = cv2.GaussianBlur(arr, (3, 3), 0)
    
    # Add random Gaussian noise
    noise = np.random.normal(0, 4.0, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(arr)

def setup_dataset():
    base_dir = "dataset"
    splits = ["Training", "Testing"]
    categories = ["glioma", "meningioma", "pituitary", "notumor"]
    
    counts = {
        "Training": 40,  # 40 images per category
        "Testing": 10    # 10 images per category
    }
    
    print("Generating synthetic brain MRI dataset...")
    for split in splits:
        for cat in categories:
            dir_path = os.path.join(base_dir, split, cat)
            os.makedirs(dir_path, exist_ok=True)
            
            for i in range(counts[split]):
                img = create_synthetic_mri(cat)
                img_path = os.path.join(dir_path, f"syn_{cat}_{i}.jpg")
                img.save(img_path)
                
    print(f"Dataset successfully created inside '{base_dir}/' directory!")
    print("Total training images:", counts["Training"] * len(categories))
    print("Total testing images:", counts["Testing"] * len(categories))

if __name__ == "__main__":
    setup_dataset()
