import torch
import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

class FeatureExtractor:
    def __init__(self, model):
        self.model = model
        self.feat_before = None
        self.feat_after = None
        self.hook_pre = None
        self.hook_post = None
        self._register_hook()

    def _register_hook(self):
        target_module = None
        target_name = ""
        for name, module in self.model.named_modules():
            if 'SemanticBottleneckModule' in str(type(module)) or 'SBM' in str(type(module)).upper():
                target_module = module
                target_name = name
                break

        def pre_hook_fn(module, input):
            self.feat_before = input[0].detach().clone()

        def post_hook_fn(module, input, output):
            self.feat_after = output.detach().clone()

        self.hook_pre = target_module.register_forward_pre_hook(pre_hook_fn)
        self.hook_post = target_module.register_forward_hook(post_hook_fn)

    def remove(self):
        if self.hook_pre: self.hook_pre.remove()
        if self.hook_post: self.hook_post.remove()

def load_yolo_boxes(txt_path, img_w, img_h):
    boxes = []
    if not os.path.exists(txt_path): return boxes
    with open(txt_path, 'r') as f:
        for line in f:
            data = list(map(float, line.strip().split()))
            if len(data) >= 5:
                cx, cy, w, h = data[1:5]
                x1, y1 = int((cx - w/2) * img_w), int((cy - h/2) * img_h)
                x2, y2 = int((cx + w/2) * img_w), int((cy + h/2) * img_h)
                boxes.append([max(0, x1), max(0, y1), min(img_w, x2), min(img_h, y2)])
    return boxes

def draw_paper_figure(weights_path, img_path, label_path, save_path, device='cuda'):
    from ultralytics import YOLO

    model = YOLO(weights_path).model.to(device).eval()
    extractor = FeatureExtractor(model)

    img_bgr = cv2.imread(img_path)

    img_h, img_w = img_bgr.shape[:2]
    gt_boxes = load_yolo_boxes(label_path, img_w, img_h)

    img_resized = cv2.resize(img_bgr, (640, 640))
    img_rgb_input = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb_input.transpose(2, 0, 1)).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        model(img_tensor)
        
    feat_before = extractor.feat_before
    feat_after = extractor.feat_after
    extractor.remove()

    diff_tensor = feat_after - feat_before
    mean_diff = torch.mean(torch.abs(diff_tensor)).item()

    feat_diff = torch.abs(diff_tensor.squeeze(0))
    hm_diff = torch.mean(feat_diff, dim=0).cpu().numpy() 
    hm_diff = cv2.GaussianBlur(hm_diff, (5, 5), 0)

    p_min = np.percentile(hm_diff, 50)
    p_max = np.percentile(hm_diff, 99.5)
    hm_diff_norm = np.clip((hm_diff - p_min) / (p_max - p_min + 1e-6), 0, 1)
    hm_diff_norm = np.power(hm_diff_norm, 3.0)


    hm_resized = cv2.resize(hm_diff_norm, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
    hm_color = cv2.applyColorMap(np.uint8(255 * hm_resized), cv2.COLORMAP_JET)
    dark_img = (img_bgr * 0.4).astype(np.uint8)
    overlay = cv2.addWeighted(dark_img, 0.3, hm_color, 0.7, 0)
    hm_delta_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    img_gt = img_bgr.copy()
    for box in gt_boxes:
        cv2.rectangle(img_gt, (box[0], box[1]), (box[2], box[3]), (0, 255, 0), 2)
    img_gt_rgb = cv2.cvtColor(img_gt, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 2, figsize=(16, 7), dpi=300)
    plt.subplots_adjust(wspace=0.03)

    axes[0].imshow(img_gt_rgb)
    axes[0].set_title(f"Input Image", fontsize=20, pad=15)
    axes[0].axis('off')

    axes[1].imshow(hm_delta_rgb)
    axes[1].set_title(f"SBM Action Map", fontsize=20, pad=15)
    axes[1].axis('off')

    plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
    plt.close()

if __name__ == "__main__":
    WEIGHTS_PT = ""
    IMAGE_DIR = ""
    LABEL_DIR = ""

    TARGET_NAME = "" #image name

    IMG_PATH = os.path.join(IMAGE_DIR, f"{TARGET_NAME}.jpg")
    LBL_PATH = os.path.join(LABEL_DIR, f"{TARGET_NAME}.txt")
    SAVE_PATH = f"SBM_ActionMap_{TARGET_NAME}.jpg"

    draw_paper_figure(WEIGHTS_PT, IMG_PATH, LBL_PATH, SAVE_PATH)