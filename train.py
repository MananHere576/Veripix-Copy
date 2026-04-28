import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import torch.nn.functional as F

from model import get_forgery_model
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

def train_model():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Firing up advanced training on: {device}")

    model = get_forgery_model().to(device)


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

    criterion = FocalLoss(alpha=0.8, gamma=2.0) 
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

            optimizer.zero_grad()
            predictions = model(images)
            loss = criterion(predictions, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress_bar.set_postfix({"Loss": f"{loss.item():.4f}"})
            
        avg_train_loss = running_loss / len(train_loader)
        

        model.eval()
        val_loss = 0.0

        with torch.no_grad(): 
            for images, masks in val_loader:
                images = images.to(device)
                masks = masks.to(device)
                predictions = model(images)
                loss = criterion(predictions, masks)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        print(f"✅ End of Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        scheduler.step(avg_val_loss)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0

            torch.save(model.state_dict(), "forgery_model_weights.pth")
            print(f"🌟 New best model saved! (Val Loss: {best_val_loss:.4f})\n")
        else:
            patience_counter += 1
            print(f"⚠️ No improvement. Patience: {patience_counter}/{early_stopping_patience}\n")
            
        if patience_counter >= early_stopping_patience:
            print(f"🛑 Early stopping triggered! The model has stopped improving.")
            break

    print("🎉 Training Complete! The absolute best weights are locked in as 'forgery_model_weights.pth'")

if __name__ == "__main__":
    train_model()