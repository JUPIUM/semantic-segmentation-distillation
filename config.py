import torch

# --- Configuration ---
DATA_PATH = './data_voc'
BATCH_SIZE = 16
NUM_WORKERS = 4
IMAGE_SIZE = (512, 512)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 21
IGNORE_INDEX = 255
EPOCHS = 50
LEARNING_RATE = 1e-4

# --- Distillation Parameters ---
# Distillation Mode Selection
USE_RESPONSE_DISTILLATION = True   # Set to False to disable response-based distillation
USE_FEATURE_DISTILLATION = False    # Set to False to disable feature-based distillation

# Response-Based Distillation
KD_ALPHA = 0.2        # Weight for hard loss (vs. ground truth) 
KD_TEMPERATURE = 4.0  # Temperature for soft loss
# Feature-Based Distillation
FEATURE_LOSS_WEIGHT = 1.0 # Weight for the feature-based cosine loss

# --- Dataset & Preprocessing ---
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
