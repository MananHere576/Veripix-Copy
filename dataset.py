import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class ForgeryDataset(Dataset):
    def __init__(self, images_dir, masks_dir, is_train=True):
        """
        Initializes the dataset loader.
        images_dir: Path to the folder with color photos.
        masks_dir: Path to the folder with black-and-white ground truth masks.
        is_train: Boolean. Set to True for training (adds noise/compression), False for testing/validation.
        """
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.is_train = is_train
        
        # Get a list of all image filenames in the images directory
        self.image_names = os.listdir(images_dir)
        
        # ADVANCED AUGMENTATION PIPELINE (For Training)
        # Keeps your RTX 3050 VRAM safe with 256x256, while adding modern camera noise
        self.train_transform = A.Compose([
            A.Resize(256, 256),
            
            # Simulate phone camera noise and digital processing
            A.OneOf([
                A.GaussNoise(p=1.0), # Updated syntax for newer albumentations
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
                A.MultiplicativeNoise(multiplier=(0.9, 1.1), p=1.0),
            ], p=0.4),
            
            # Simulate social media/web saving compression
            A.ImageCompression(quality_range=(60, 100), p=0.5), # Updated syntax here too
            
            # Simulate HDR and auto-white balance shifts
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.4),
            
            # Standard ImageNet normalization (helps the EfficientNet backbone)
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        # BASIC PIPELINE (For Validation/Testing - No Noise added)
        self.val_transform = A.Compose([
            A.Resize(256, 256),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

    def __len__(self):
        # Tells PyTorch how many images we have in total
        return len(self.image_names)

    def __getitem__(self, idx):
        # 1. Get the filename for the current image
        img_name = self.image_names[idx]
        img_path = os.path.join(self.images_dir, img_name)
        
        # 2. Open the image using OpenCV (and convert BGR to standard RGB)
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 3. Handle Masks (With support for missing masks on real photos)
        # Check for both common extensions just in case
        mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(self.masks_dir, mask_name) 

        if os.path.exists(mask_path):
            # Load actual mask as grayscale
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            
            # SAFEGUARD: Sometimes dataset masks have slightly different resolutions than the source image.
            # If so, forcibly resize the mask to match the image perfectly before augmentation.
            if mask is not None and (mask.shape[0] != image.shape[0] or mask.shape[1] != image.shape[1]):
                # cv2.resize expects (width, height) which is (shape[1], shape[0])
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                
        else:
            mask = None # Trigger the magic fix below if the file didn't exist

        # MAGIC FIX FOR REAL PHONE PHOTOS or unreadable masks: 
        if mask is None:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

        # 4. Apply the augmentations and resizes
        transform = self.train_transform if self.is_train else self.val_transform
        
        # Albumentations transforms the image and mask together so they stay perfectly aligned
        augmented = transform(image=image, mask=mask)
        image = augmented['image']
        mask = augmented['mask']

        # 5. Format the mask for PyTorch segmentation
        # Add channel dimension [1, H, W] and scale 0 to 1
        mask = mask.unsqueeze(0).float() / 255.0
        
        # Ensure the mask is strictly binary (0.0 for real, 1.0 for forged)
        mask = torch.round(mask)

        return image, mask