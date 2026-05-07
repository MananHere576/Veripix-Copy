import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ExifTags
import io

def compute_ela(image_path, quality=90):
    original = Image.open(image_path).convert('RGB')

    buffer = io.BytesIO()
    original.save(buffer, 'JPEG', quality=quality)
    buffer.seek(0)

    compressed = Image.open(buffer)

    ela_image = ImageChops.difference(original, compressed)

    extrema = ela_image.getextrema()
    max_diff = max([ex[1] for ex in extrema])

    if max_diff == 0:
        max_diff = 1

    scale = 255.0 / max_diff
    ela_image = ImageEnhance.Brightness(ela_image).enhance(scale)

    ela_array = np.array(ela_image)

    # Feature: mean intensity
    ela_feature = np.mean(ela_array)

    return ela_array, ela_feature

def compute_histogram_features(image_path):
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    hist_features = []

    for i in range(3):  # R, G, B
        hist = cv2.calcHist([image], [i], None, [256], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        hist_features.extend(hist[:50])  # reduce size

    return np.array(hist_features)

def compute_noise_features(image_path):
    image = cv2.imread(image_path, 0)  
    blur = cv2.GaussianBlur(image, (5, 5), 0)
    noise = image.astype(np.float32) - blur.astype(np.float32)

    noise_mean = np.mean(noise)
    noise_std = np.std(noise)

    return np.array([noise_mean, noise_std])

def extract_metadata_features(image_path):
    image = Image.open(image_path)

    metadata = {}

    try:
        exif_data = image._getexif()
        if exif_data:
            for tag, value in exif_data.items():
                decoded = ExifTags.TAGS.get(tag, tag)
                metadata[decoded] = value
    except:
        pass

    has_exif = 1 if metadata else 0
    software_flag = 0

    if "Software" in metadata:
        software_flag = 1

    return np.array([has_exif, software_flag])

def extract_all_features(image_path):
    ela_img, ela_feat = compute_ela(image_path)
    hist_feat = compute_histogram_features(image_path)
    noise_feat = compute_noise_features(image_path)
    meta_feat = extract_metadata_features(image_path)

    feature_vector = np.concatenate((
        [ela_feat],
        hist_feat,
        noise_feat,
        meta_feat
    ))

    return feature_vector

if __name__ == "__main__":
    img_path = "test.jpg"  

    features = extract_all_features(img_path)
    print("Feature vector shape:", features.shape)
    print("Sample features:", features[:10])