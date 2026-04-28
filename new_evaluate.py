import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from new_model import HybridResNetViT
from dataset import ForgeryDataset

def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"📊 Starting Evaluation on: {device}")

    model = HybridResNetViT().to(device)
    try:
        model.load_state_dict(torch.load("new_hybrid_model_weights.pth"))
        print("✅ Hybrid Weights Loaded Successfully!")
    except Exception as e:
        print("❌ Error loading weights. Did training finish saving?")
        return
    
    model.eval()

    full_dataset = ForgeryDataset(
        images_dir="datasets/casia_v2/images", 
        masks_dir="datasets/casia_v2/masks",
        is_train=False 
    )

    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    _, val_dataset = random_split(full_dataset, [train_size, val_size])

    test_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    correct_predictions = 0
    total_images = 0

    print("🔎 Scanning validation dataset to calculate accuracy...")

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            masks = masks.to(device)
            
            true_labels = masks.view(masks.size(0), -1).max(dim=1)[0].unsqueeze(1)
            
            pred_cls, _ = model(images)
            
            probabilities = torch.sigmoid(pred_cls)
            predicted_labels = (probabilities > 0.5).float()

            correct_predictions += (predicted_labels == true_labels).sum().item()
            total_images += true_labels.size(0)

    accuracy = (correct_predictions / total_images) * 100
    print("\n" + "="*50)
    print(f"🏆 FINAL MODEL ACCURACY: {accuracy:.2f}%")
    print("="*50)
    print(f"Correctly Identified: {int(correct_predictions)} out of {total_images} images.")

if __name__ == "__main__":
    evaluate_model()