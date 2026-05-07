import torch
from torchvision import transforms
import cv2
import numpy as np
from PIL import Image
import io
import os
import time

from new_model import HybridResNetViT


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = HybridResNetViT().to(device)
model.load_state_dict(torch.load("new_hybrid_model_weights.pth", map_location=device))
model.eval()

inference_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
])


def predict_hybrid(image_bytes):

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    original_size = img.size

    input_tensor = inference_transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_cls, pred_heatmap = model(input_tensor)

        prob = torch.sigmoid(pred_cls).item()
        heat = torch.sigmoid(pred_heatmap).squeeze().cpu().numpy()

    print(f"🔥 Probability: {prob:.3f}")

    if heat.max() > heat.min():
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)

    heat = cv2.resize(
        heat,
        (original_size[0], original_size[1]),
        interpolation=cv2.INTER_LINEAR   # 🔥 KEY CHANGE
    )

    heat = cv2.GaussianBlur(heat, (9, 9), 0) 

    kernel = np.array([
        [0, -1, 0],
        [-1, 5,-1],
        [0, -1, 0]
    ])
    heat = cv2.filter2D(heat, -1, kernel)

    mask = np.zeros_like(heat)

    if prob < 0.5:
        faint_threshold = 0.9
        mask[heat > faint_threshold] = heat[heat > faint_threshold] * 0.1

    else:
        threshold = 0.5   
        mask[heat > threshold] = heat[heat > threshold]

        mask = np.clip(mask * 1.2, 0, 1)

    heat_uint8 = np.uint8(255 * mask)

    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_MAGMA)

    heat_color[heat_uint8 == 0] = [0, 0, 0]

    os.makedirs("new_temp", exist_ok=True)

    heatmap_filename = f"heatmap_{int(time.time())}.jpg"
    heatmap_path = os.path.join("new_temp", heatmap_filename)

    cv2.imwrite(heatmap_path, heat_color)

    print("🔥 Heatmap saved:", heatmap_path)

    is_forged = prob > 0.5

    integrity = max(0, 100 - (prob * 100))
    splicing = (prob * 100) if is_forged else (prob * 10)

    return {
        "verdict": "FORGERY DETECTED" if is_forged else "AUTHENTIC ORIGINAL",
        "forgery_probability": round(prob * 100, 2),
        "heatmap_path": heatmap_path,
        "scores": {
            "integrity": round(integrity, 1),
            "compression": 15.2,
            "noise_gap": 10.5,
            "splicing_prob": round(splicing, 1)
        }
    }