import torch
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import os

from new_model import HybridResNetViT
from model import get_forgery_model


def predict_forgery(image_path,
                    hybrid_path="new_hybrid_model_weights.pth",
                    heatmap_path="forgery_model_weights.pth"):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hybrid_model = HybridResNetViT()
    hybrid_model.load_state_dict(
        torch.load(hybrid_path, map_location=device, weights_only=True)
    )
    hybrid_model.to(device)
    hybrid_model.eval()

    heatmap_model = get_forgery_model()
    heatmap_model.load_state_dict(
        torch.load(heatmap_path, map_location=device, weights_only=True)
    )
    heatmap_model.to(device)
    heatmap_model.eval()

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])

    raw_image = Image.open(image_path).convert("RGB")
    input_tensor = transform(raw_image).unsqueeze(0).to(device)

    with torch.no_grad():
        pred_cls, _ = hybrid_model(input_tensor)
        prob = torch.sigmoid(pred_cls).item()

    print(f"🔥 Hybrid Probability: {prob:.3f}")

    heatmap = np.zeros((256, 256, 3), dtype=np.uint8)

    if prob >= 0.7:   

        with torch.no_grad():
            output = heatmap_model(input_tensor)
            mask = torch.sigmoid(output).squeeze().cpu().numpy()

        # normalize
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)

        heat_uint8 = np.uint8(mask * 255)

        threshold = np.percentile(heat_uint8, 85)
        heat_uint8[heat_uint8 < threshold] = 0

        area_ratio = np.mean(heat_uint8 > 0)
        print(f"📊 Area Ratio: {area_ratio:.4f}")

        if area_ratio >= 0.03:   # 🔥 only show strong regions
            heatmap = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_MAGMA)
            heatmap[heat_uint8 == 0] = [0, 0, 0]
        else:
            print("⚠ Weak heatmap suppressed")

    else:
        print("✅ Authentic → No heatmap")

    os.makedirs("temp_uploads", exist_ok=True)

    output_filename = f"heatmap_{os.path.basename(image_path)}.png"
    output_path = os.path.join("temp_uploads", output_filename)

    cv2.imwrite(output_path, heatmap)

    print(f"🔥 Final heatmap saved: {output_path}")

    return output_path


if __name__ == "__main__":
    test_img = "datasets/casia_v2/images/forged_0.jpg"

    if os.path.exists(test_img):
        predict_forgery(test_img)
    else:
        print(f"File {test_img} not found.")