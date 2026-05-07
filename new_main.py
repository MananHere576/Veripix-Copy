from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import shutil
import os
import time

from new_predict import predict_hybrid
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

UPLOAD_DIR = "new_temp"
os.makedirs(UPLOAD_DIR, exist_ok=True)

app.mount("/files", StaticFiles(directory=UPLOAD_DIR), name="files")


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    print(f"📥 Received file for analysis: {file.filename}")

    timestamp = int(time.time())
    safe_filename = f"{timestamp}_{file.filename.replace(' ', '_')}"
    file_path = os.path.join(UPLOAD_DIR, safe_filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    print("📁 Saved original:", file_path)

    try:
        meta_results = scan_metadata(file_path)

        with open(file_path, "rb") as f:
            image_bytes = f.read()

        results = predict_hybrid(image_bytes)

        heatmap_path = predict_forgery(file_path)

        if heatmap_path:
            heatmap_filename = os.path.basename(heatmap_path)
            new_heatmap_path = os.path.join(UPLOAD_DIR, heatmap_filename)

            if not os.path.exists(new_heatmap_path):
                try:
                    shutil.move(heatmap_path, new_heatmap_path)
                    print("📁 Heatmap moved to:", new_heatmap_path)
                except Exception as e:
                    print("⚠️ Could not move heatmap:", e)

            heatmap_path = new_heatmap_path

        if not heatmap_path or not os.path.exists(heatmap_path):
            print("⚠️ Heatmap missing → using original")
            heatmap_path = file_path

        results["filename"] = safe_filename
        results["heatmap_filename"] = os.path.basename(heatmap_path)

        results["metadata"] = meta_results

        # 🔥 DEBUG URLs
        print("🌐 ORIGINAL URL:", f"http://127.0.0.1:8000/files/{safe_filename}")
        print("🌐 HEATMAP URL:", f"http://127.0.0.1:8000/files/{os.path.basename(heatmap_path)}")

        print(f"✅ Analysis Complete: {results.get('verdict', 'No verdict')}")

        return results

    except Exception as e:
        print(f"❌ Error during inference: {e}")
        return {"error": str(e)}


if __name__ == "__main__":
    import uvicorn
    print("🌐 Starting VeriPix Hybrid API Server on port 8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)