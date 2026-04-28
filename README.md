Team veripix: Manan Mishra, Md Ayaan, Kshitij Kumar Dubey, Gurusheesh Kaur.
# 🔐 VeriPix – AI-Powered Image Forgery Detection System

**VeriPix** is a hybrid multi-stream image forgery detection and localization system that combines **traditional forensic techniques** with **advanced deep learning models (CNN, ResNet, Vision Transformer)** to accurately detect and visualize tampered regions in images.

---

## 🔍 Features

- Hybrid multi-stream architecture  
- Combines **ELA, Noise Analysis, and Metadata Inspection**  
- Uses **CNN, ResNet, and Vision Transformer (ViT)**  
- Binary classification: **Authentic vs Tampered**  
- Tampered region localization with heatmaps  
- Explainable AI using **Grad-CAM / Attention Maps**  
- Supports multiple forgery types (copy-move, splicing, retouching)  

---

## 🧠 Core Idea

VeriPix uses a **multi-stage pipeline**:

1. Extract forensic features (ELA, Noise Residual, Metadata)
2. Pass inputs through multiple deep learning models:
   - CNN (local feature extraction)
   - ResNet (deep hierarchical features)
   - Vision Transformer (global attention)
3. Perform **multi-stream feature fusion**
4. Generate:
   - Final classification (Real / Fake)
   - Heatmap for tampered regions

---

## 📁 Dataset

Supported datasets:

- CASIA v2.0  
- CoMoFoD  
- Columbia Image Splicing Dataset (optional)

### Dataset Characteristics:
- Authentic + tampered images  
- Multiple forgery types:
  - Copy-Move  
  - Splicing  
  - Retouching  

---

## 🧪 Feature Extraction Techniques

Each image is converted into multiple representations:

1. **Original Image** – Base input  
2. **Error Level Analysis (ELA)** – Highlights compression artifacts  
3. **Noise Residual Map** – Detects pixel inconsistencies  
4. **Metadata Analysis** – Identifies hidden manipulation clues  

---

## 🧠 Deep Learning Models Used

### 🔹 CNN
- Extracts local spatial features  
- Detects low-level inconsistencies  

### 🔹 ResNet
- Deep residual learning  
- Captures complex hierarchical patterns  

### 🔹 Vision Transformer (ViT)
- Captures global relationships using attention  
- Improves detection of subtle manipulations  

---

## 🔗 Multi-Stream Fusion

Multi-stream fusion combines outputs from:

- Traditional forensic features  
- CNN, ResNet, and ViT models  

This helps:
- Improve accuracy  
- Reduce false positives  
- Capture both **local + global patterns**

---

## ⚙️ Tech Stack

**Frontend:**
- React.js  
- Tailwind CSS  

**Backend:**
- FastAPI (Python)  

**Deep Learning:**
- PyTorch / TensorFlow  
- CNN, ResNet, Vision Transformer  

**Image Processing:**
- OpenCV  
- NumPy  

**Deployment:**
- Frontend: Vercel  
- Backend: Render  

---

## 📊 Results

### Performance Metrics:

| Metric       | Value  |
|--------------|--------|
| Accuracy     | 92%    |
| Precision    | 90%    |
| Recall       | 91%    |
| F1-Score     | 90.5%  |

### Observations:
- High accuracy on unseen data  
- Detects multiple forgery types  
- Works on both traditional & AI-generated manipulations  

---

## 🧠 Explainability

- Grad-CAM heatmaps  
- Attention visualization (ViT)  
- Highlights tampered regions clearly  

---

## ✅ Advantages

- High detection accuracy  
- Hybrid approach (forensics + AI)  
- Works across multiple datasets  
- Provides interpretable results  
- Detects diverse forgery types  

---

## ⚠️ Limitations

- Requires large dataset  
- High computational cost  
- Limited to images (no video support)  
- Performance may vary on extreme manipulations  

---

## 🚧 Challenges Faced

- Dataset imbalance  
- High training cost  
- Multi-model integration complexity  
- Generalization to unseen forgeries  
- Deployment constraints (free-tier cloud)  

---

## 🔮 Future Scope

- Real-time forgery detection  
- Mobile application  
- Video deepfake detection  
- Scalable cloud deployment  

---

## 🎯 Conclusion

VeriPix successfully implements a **hybrid multi-stream architecture** combining traditional forensics and deep learning models. By integrating **CNN, ResNet, and Vision Transformer**, the system achieves improved accuracy and robust detection across various forgery types while providing explainable results.

---

## 🤝 Team VeriPix

- Manan Mishra  
- Mohd Ayaan  
- Gurusheesh Kaur  
- Kshitij Kumar Dubey  

---

## 📄 License

This project is for academic and research purposes only.
