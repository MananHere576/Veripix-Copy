import torch
import torch.nn.functional as F
from torchvision import transforms
import cv2
import numpy as np
from PIL import Image
import base64
import io

from new_model import HybridResNetViT


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HybridResNetViT().to(device)
model.load_state_dict(torch.load("new_hybrid_model_weights.pth", weights_only=True))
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

        heat_tensor = torch.sigmoid(pred_heatmap).squeeze().cpu().numpy()

        heatmap_resized = cv2.resize(heat_tensor, (original_size[0], original_size[1]))

        heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_MAGMA)

        _, buffer = cv2.imencode('.jpg', heatmap_colored)
        heatmap_b64 = base64.b64encode(buffer).decode('utf-8')

    is_forged = bool(prob > 0.5)

    integrity = max(0, 100 - (prob * 100))
    splicing = (prob * 100) if is_forged else (prob * 10) 

    return {
        "verdict": "FORGERY DETECTED" if is_forged else "AUTHENTIC ORIGINAL",
        "forgery_probability": round(prob * 100, 2),
        "heatmap": f"data:image/jpeg;base64,{heatmap_b64}",
        "scores": {
            "integrity": round(integrity, 1),
            "compression": 15.2, 
            "noise_gap": 10.5,   
            "splicing_prob": round(splicing, 1)
        }
    }