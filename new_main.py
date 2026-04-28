from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from new_predict import predict_hybrid

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    print(f"📥 Received file for analysis: {file.filename}")

    image_bytes = await file.read()

    try:
        results = predict_hybrid(image_bytes)
        print(f"✅ Analysis Complete: {results['verdict']}")
        return results
    except Exception as e:
        print(f"❌ Error during inference: {e}")
        return {"error": str(e)}

if __name__ == "__main__":
    import uvicorn
    print("🌐 Starting VeriPix Hybrid API Server on port 8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)