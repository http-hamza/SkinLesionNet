# SkinLesionNet

SkinLesionNet is a deep learning–based image classification system designed to classify
skin lesion images into eight disease categories using convolutional neural networks
and transfer learning. The project includes model training, evaluation, and deployment
as a REST API using FastAPI.

> ⚠️ Disclaimer: This system is intended for educational and research purposes only.
> It does NOT provide medical diagnosis.

---

## 🧠 Disease Classes

The model classifies images into the following 8 categories:

1. Actinic keratosis  
2. Basal cell carcinoma  
3. Benign keratosis  
4. Dermatofibroma  
5. Melanocytic nevus  
6. Melanoma  
7. Squamous cell carcinoma  
8. Vascular lesion  

---

## 🏗️ Project Structure

SkinLesionNet/
│
├── data/
│ ├── raw/ # Original Kaggle dataset (unchanged)
│ └── processed/ # Train / validation / test splits
│
├── notebooks/ # Jupyter notebooks for EDA & experiments
│
├── models/
│ ├── saved_model/ # Trained model
│ ├── checkpoints/ # Intermediate checkpoints
│ └── label_mapping.json # Class index mapping
│
├── api/ # FastAPI application
│
├── reports/ # Evaluation outputs & plots
│
├── requirements.txt
├── README.md
└── .gitignore

yaml
Copy code

---

## ⚙️ Tech Stack

- **Language:** Python 3.9+
- **Deep Learning:** TensorFlow / Keras
- **Model Architecture:** Transfer Learning (EfficientNet / MobileNet)
- **API Framework:** FastAPI
- **Testing:** Postman
- **Dataset Source:** Kaggle

---

## 📦 Installation

### 1. Clone the repository
```bash
git clone https://github.com/http-hamza/SkinLesionNet.git
cd SkinLesionNet
2. Create virtual environment
bash
Copy code
python -m venv venv
source venv/bin/activate   # Linux / macOS
venv\Scripts\activate      # Windows
3. Install dependencies
bash
Copy code
pip install -r requirements.txt
📊 Model Training Workflow
Download dataset from Kaggle

Place dataset in data/raw/

Preprocess and augment images

Train model using transfer learning

Evaluate using validation & test sets

Save trained model and label mapping

🚀 API Usage (FastAPI)
Upload an image via POST request

Receive predicted class and confidence score

API documentation available via Swagger UI

text
Copy code
http://127.0.0.1:8000/docs
📈 Evaluation Metrics
Accuracy

Precision

Recall

F1-score

Confusion Matrix

📌 Important Notes
This project does not replace medical professionals

Predictions should be interpreted cautiously

Dataset imbalance may affect performance
# uvicorn api.main:app --reload