import torch
import matplotlib.pyplot as plt
from PIL import Image
import torchvision.transforms as transforms
import os
import numpy as np
from model import get_forgery_model

def predict_forgery(image_path, model_path="forgery_model_weights.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = get_forgery_model()
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
    ])
    
    raw_image = Image.open(image_path).convert("RGB")

    display_image = raw_image.resize((256, 256), Image.Resampling.LANCZOS)
    input_tensor = transform(raw_image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probability_mask = torch.sigmoid(output)

    mask = probability_mask.squeeze().cpu().numpy()

    if mask.max() > mask.min():
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))

    ax1.set_title("Evidence: Original Image", fontweight='bold')
    ax1.imshow(np.array(display_image).astype('uint8'))
    ax1.axis("off")

    ax2.set_title("Analysis: Forgery Heatmap", fontweight='bold')
    im = ax2.imshow(mask, cmap='magma', interpolation='bilinear')
    ax2.axis("off")
    
    plt.tight_layout()


    os.makedirs("temp_uploads", exist_ok=True)
    output_filename = f"heatmap_{os.path.basename(image_path)}.png"
    output_path = os.path.join("temp_uploads", output_filename)

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Side-by-side result saved for Web: {output_path}")

    print("🚀 Opening local preview...")
    plt.show() 
    
    plt.close(fig) 
    return output_path

if __name__ == "__main__":

    test_img = "datasets/casia_v2/images/forged_0.jpg" 
    if os.path.exists(test_img):
        predict_forgery(test_img)
    else:
        print(f"File {test_img} not found. Please check path.")