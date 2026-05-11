import os
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

def analyze_yolo_areas(label_dir, image_dir, target_size=640, lower_percentile=0, upper_percentile=100):
    areas = []
    label_files = [f for f in os.listdir(label_dir) if f.endswith('.txt') and f != 'classes.txt']
    valid_extensions = ['.jpg', '.png', '.jpeg', '.bmp', '.JPG', '.PNG']
    
    for label_file in label_files:
        base_name = os.path.splitext(label_file)[0]
        img_path = None

        for ext in valid_extensions:
            temp_path = os.path.join(image_dir, base_name + ext)
            if os.path.exists(temp_path):
                img_path = temp_path
                break
                
        if img_path is None:
            continue
            
        try:
            with Image.open(img_path) as img:
                img_width, img_height = img.size

            ratio = min(target_size / img_width, target_size / img_height)
                
            with open(os.path.join(label_dir, label_file), 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        norm_w = float(parts[3])
                        norm_h = float(parts[4])
                        orig_abs_w = norm_w * img_width
                        orig_abs_h = norm_h * img_height
                        scaled_w = orig_abs_w * ratio
                        scaled_h = orig_abs_h * ratio
                        area = scaled_w * scaled_h
                        areas.append(area)
                        
        except Exception as e:
            print(f"Error in {label_file}: {e}")
            
    if not areas:
        print("No labels or images！")
        return
        
    areas = np.array(areas)
    total_boxes = len(areas)

    lower_bound = np.percentile(areas, lower_percentile)
    upper_bound = np.percentile(areas, upper_percentile)

    filtered_areas = areas[(areas >= lower_bound) & (areas <= upper_bound)]
    filtered_boxes = len(filtered_areas)

    print("-" * 50)
    print(f"Data Overview: Found a total of {total_boxes} bounding boxes.")
    print(f"Valid Data: {filtered_boxes} bounding boxes remaining ({total_boxes - filtered_boxes} removed).")
    print("-" * 50)

    min_area = np.min(filtered_areas)
    max_area = np.max(filtered_areas)
    mean_area = np.mean(filtered_areas)
    median_area = np.median(filtered_areas)

    print(f"[After Resize] Minimum Area: {min_area:.2f} pixels^2")
    print(f"[After Resize] Maximum Area: {max_area:.2f} pixels^2")
    print(f"[After Resize] Mean Area: {mean_area:.2f} pixels^2")
    print(f"[After Resize] Median Area: {median_area:.2f} pixels^2")
    print("-" * 50)

if __name__ == "__main__":
    LABELS_DIR = ""
    IMAGES_DIR = ""

    analyze_yolo_areas(
        LABELS_DIR,
        IMAGES_DIR,
        target_size=640,
        lower_percentile=3, 
        upper_percentile=97
    )