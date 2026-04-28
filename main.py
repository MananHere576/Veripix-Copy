from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import shutil
import os
import time
import numpy as np
import cv2  
from PIL import Image, ImageChops

from metadata import scan_metadata
from predict import predict_forgery

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.mount("/files", StaticFiles(directory=UPLOAD_DIR), name="files")

def apply_adaptive_threshold(heatmap_path):
    """
    Cleans ONLY the heatmap. 
    It wipes out 'Google Sand' but preserves the forgery 'Glow'.
    """
    try:
        
        img_bgr = cv2.imread(heatmap_path)
        if img_bgr is None:
            return None
            
        
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        
        ret, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
       
        cleaned_heatmap = cv2.bitwise_and(img_bgr, img_bgr, mask=mask)
        
        cv2.imwrite(heatmap_path, cleaned_heatmap)
        
        print(f"📊 Adaptive Engine: Noise Gate set to {ret}")
        return ret
    except Exception as e:
        print(f"Adaptive Thresholding Error: {e}")
        return None

@app.post("/analyze/")
async def analyze_image(file: UploadFile = File(...)):

    timestamp = int(time.time())
    base_name = os.path.basename(file.filename).replace(" ", "_")
    safe_filename = f"{timestamp}_{base_name}"
    

    file_path = os.path.join(UPLOAD_DIR, safe_filename)
    
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    meta_results = scan_metadata(file_path)
    
    heatmap_path = predict_forgery(file_path)

    auto_threshold_val = apply_adaptive_threshold(heatmap_path)
    
    if auto_threshold_val:
        meta_results["auto_threshold"] = round(auto_threshold_val, 2)

    final_original_url = safe_filename

    final_heatmap_url = os.path.basename(heatmap_path)
    
    return {
        "filename": final_original_url,
        "heatmap_filename": final_heatmap_url,
        "metadata": meta_results
    }
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
