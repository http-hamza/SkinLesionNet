import tensorflow as tf
import json
import os

# Base directory (api/)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Project root
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

# Paths
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "saved_model.keras")
LABEL_PATH = os.path.join(PROJECT_ROOT, "models", "label_mapping.json")

# Safety checks
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

if not os.path.exists(LABEL_PATH):
    raise FileNotFoundError(f"Label mapping file not found at {LABEL_PATH}")

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load labels
with open(LABEL_PATH, "r") as f:
    label_mapping = json.load(f)

class_names = list(label_mapping.keys())
index_to_label = {i: label for i, label in enumerate(class_names)}
print("✅ Model loaded successfully")
print("✅ Classes:", class_names)
