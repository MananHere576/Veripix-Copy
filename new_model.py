import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

class HybridResNetViT(nn.Module):
    def __init__(self):
        super(HybridResNetViT, self).__init__()
        
        # ---------------------------------------------------
        # 1. THE RESNET STREAM (For spatial features & Heatmap)
        # ---------------------------------------------------
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.resnet_features = nn.Sequential(*list(resnet.children())[:-2])

        self.heatmap_decoder = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=16, mode='bilinear', align_corners=True),
            nn.Conv2d(128, 1, kernel_size=1) # Output is a 1-channel mask
        )

        # ---------------------------------------------------
        # 2. THE VISION TRANSFORMER (ViT) STREAM (For Global Context)
        # ---------------------------------------------------

        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        self.vit.heads = nn.Identity() 

        # ---------------------------------------------------
        # 3. THE FUSION HEAD (Combining ResNet + ViT)
        # ---------------------------------------------------
        self.resnet_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        self.fusion_classifier = nn.Sequential(
            nn.Linear(512 + 768, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1) 
        )

    def forward(self, x):
        # -- ResNet Path --
        res_features = self.resnet_features(x)  
        
        heatmap = self.heatmap_decoder(res_features)

        res_global = self.resnet_pool(res_features).view(x.size(0), -1)

        # -- ViT Path --
        x_vit = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        vit_global = self.vit(x_vit) 

        # -- FUSION --
        combined_features = torch.cat((res_global, vit_global), dim=1) 
        final_prediction = self.fusion_classifier(combined_features)

        return final_prediction, heatmap


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing new ResNet+ViT model on: {device}")
    
    model = HybridResNetViT().to(device)
    dummy_image = torch.randn(1, 3, 256, 256).to(device)
    
    pred, heat = model(dummy_image)
    print(f"Prediction Output Shape: {pred.shape}") 
    print(f"Heatmap Output Shape: {heat.shape}")    
    print("✅ Architecture works perfectly!")