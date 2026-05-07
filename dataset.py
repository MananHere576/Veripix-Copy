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

        self.image_names = os.listdir(images_dir)

        self.train_transform = A.Compose([
            A.Resize(256, 256),

            A.OneOf([
                A.GaussNoise(p=1.0), 
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
                A.MultiplicativeNoise(multiplier=(0.9, 1.1), p=1.0),
            ], p=0.4),
            
            A.ImageCompression(quality_range=(60, 100), p=0.5), 

            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05, p=0.4),

            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

        self.val_transform = A.Compose([
            A.Resize(256, 256),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):

        img_name = self.image_names[idx]
        img_path = os.path.join(self.images_dir, img_name)

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask_name = img_name.replace('.jpg', '.png').replace('.jpeg', '.png')
        mask_path = os.path.join(self.masks_dir, mask_name) 

        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

            if mask is not None and (mask.shape[0] != image.shape[0] or mask.shape[1] != image.shape[1]):
                mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
                
        else:
            mask = None 

        if mask is None:
            mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)

        transform = self.train_transform if self.is_train else self.val_transform

        augmented = transform(image=image, mask=mask)
        image = augmented['image']
        mask = augmented['mask']

        mask = mask.unsqueeze(0).float() / 255.0

        mask = torch.round(mask)

        return image, mask