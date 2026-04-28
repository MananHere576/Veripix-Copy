import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import torch.nn.functional as F

from new_model import HybridResNetViT
from dataset import ForgeryDataset

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.8, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        bce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-bce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * bce_loss
        return focal_loss.mean()

def train_hybrid_model():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Firing up HYBRID training on: {device}")

    model = HybridResNetViT().to(device)

    full_dataset = ForgeryDataset(
        images_dir="datasets/casia_v2/images", 
        masks_dir="datasets/casia_v2/masks",
        is_train=True 
    )
    
    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    # 4. The Math (DUAL LOSS SYSTEM)
    criterion_classification = nn.BCEWithLogitsLoss() 
    criterion_segmentation = FocalLoss(alpha=0.8, gamma=2.0) 
    
    optimizer = optim.Adam(model.parameters(), lr=0.0001) 
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)

    best_val_loss = float('inf')
    patience_counter = 0
    early_stopping_patience = 5 
    epochs = 20 
    

    for epoch in range(epochs):
    
        model.train() 
        running_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [TRAIN]")
        
        for images, masks in progress_bar:
            images = images.to(device)
            masks = masks.to(device)

            labels = masks.view(masks.size(0), -1).max(dim=1)[0].unsqueeze(1)

            optimizer.zero_grad()

            pred_cls, pred_heatmap = model(images)

            loss_cls = criterion_classification(pred_cls, labels)
            loss_seg = criterion_segmentation(pred_heatmap, masks)

            total_loss = loss_cls + loss_seg
            
            total_loss.backward()
            optimizer.step()

            running_loss += total_loss.item()
            progress_bar.set_postfix({"Loss": f"{total_loss.item():.4f}"})
            
        avg_train_loss = running_loss / len(train_loader)

        model.eval()
        val_loss = 0.0
        
        with torch.no_grad(): 
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                labels = masks.view(masks.size(0), -1).max(dim=1)[0].unsqueeze(1)
                
                pred_cls, pred_heatmap = model(images)
                loss_cls = criterion_classification(pred_cls, labels)
                loss_seg = criterion_segmentation(pred_heatmap, masks)
                
                val_loss += (loss_cls + loss_seg).item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"✅ End of Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
        
        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), "new_hybrid_model_weights.pth")
            print(f"🌟 New best HYBRID model saved! (Val Loss: {best_val_loss:.4f})\n")
        else:
            patience_counter += 1
            print(f"⚠️ No improvement. Patience: {patience_counter}/{early_stopping_patience}\n")
            
        if patience_counter >= early_stopping_patience:
            print(f"🛑 Early stopping triggered!")
            break

    print("🎉 Training Complete! Weights saved as 'new_hybrid_model_weights.pth'")

if __name__ == "__main__":
    train_hybrid_model()