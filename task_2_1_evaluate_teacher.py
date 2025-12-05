# task_2_1_evaluate_teacher.py

import torch
import torchvision.models as models
from torchmetrics import JaccardIndex
from torchvision.models.segmentation import FCN_ResNet50_Weights
from tqdm import tqdm

import config
import utils

def evaluate_model():
    """
    Main evaluation function.
    """
    print(f"Starting evaluation on {config.DEVICE}...")
    
    # 1. Load Dataset
    val_loader = utils.get_dataloader(config.DATA_PATH, train_set=False)
    
    # 2. Load Teacher Model
    print("Loading FCN-ResNet50 (Teacher) model...")
    teacher_model = models.segmentation.fcn_resnet50(
        weights=FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1  # 
    )
    teacher_model = teacher_model.to(config.DEVICE)
    teacher_model.eval()  # Set to evaluation mode 
    
    # 3. Initialize Metric
    miou_metric = JaccardIndex(
        task="multiclass",          # Specify the task
        num_classes=config.NUM_CLASSES,
        ignore_index=config.IGNORE_INDEX,
        average="macro"             # This makes it "Mean" IoU (average across classes)
    ).to(config.DEVICE)
    
    # 4. Evaluation Loop
    print("Running evaluation...")
    with torch.no_grad():  # 
        for images, targets in tqdm(val_loader, desc="Validation"):
            images = images.to(config.DEVICE)
            targets = targets.to(config.DEVICE)
            
            # Forward pass
            outputs = teacher_model(images)['out']  # 
            
            # Get predictions (class index)
            preds = torch.argmax(outputs, dim=1)  # 
            
            # Update metric state
            miou_metric.update(preds, targets)  # 
            
    # 5. Compute Final Metric
    mean_iou = miou_metric.compute()  # 
    
    print("\n--- Evaluation Complete ---")
    print(f"Model: FCN-ResNet50 (COCO_WITH_VOC_LABELS_V1)")
    print(f"Mean IoU (mIoU): {mean_iou.item():.6f}")

if __name__ == "__main__":
    evaluate_model()