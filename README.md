# 🔍 Blind Image Forgery Detection

An AI-powered system that detects whether an image is **genuine or forged** using deep learning.  
The application includes a **Flask web interface** for real-time predictions and **Grad-CAM visualization** for model interpretability.

---

## 📌 Features

- 🧠 CNN-based image classification (Genuine vs Forged)
- 📊 Confidence score for predictions
- 🔥 Grad-CAM heatmap visualization (Explainable AI)
- 🌐 Flask web application for real-time use
- 🖼️ Image upload and instant result display

---

## 🛠️ Tech Stack

- **Programming Language:** Python  
- **Deep Learning:** TensorFlow, Keras  
- **Image Processing:** OpenCV  
- **Web Framework:** Flask  
- **Libraries:** NumPy, scikit-learn  

---

## 🧠 Model Architecture

- Convolutional Neural Network (CNN)
- Conv2D → BatchNormalization → MaxPooling
- Fully connected Dense layers
- Dropout for regularization
- Binary classification using Sigmoid activation

---

## 📊 Dataset

- CASIA Image Tampering Dataset  and Defacto Dataset
- Contains both **genuine (Au)** and **forged (Tp)** images  
- Used for training and evaluation

---

## ⚙️ How It Works

1. User uploads an image via the web interface  
2. Image is preprocessed (resized, normalized)  
3. Model predicts whether the image is **genuine or forged**  
4. Confidence score is generated  
5. Grad-CAM highlights regions influencing the prediction  

---

## 🚀 How to Run Locally

### 1️⃣ Clone the repository

```bash
git clone https://github.com/yourusername/Blind_Image_Forgery_Detection.git
cd Blind_Image_Forgery_Detection