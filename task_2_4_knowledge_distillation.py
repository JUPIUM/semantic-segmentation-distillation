# task_2_4_train_distillation.py

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision.models as models
from torchvision.models.segmentation import FCN_ResNet50_Weights
from torchvision.models.feature_extraction import create_feature_extractor
from tqdm import tqdm

# Import the student model definition
from task_2_2_student_model import StudentModel, run_evaluation

import config
import utils


# === 1. Canonical Distillation Loss ===
class DistillationLoss(nn.Module):
    """
    Implements the Hinton-style Knowledge Distillation loss.
    Formula: L = alpha * H(y, sigma(zs, T=1)) + beta * H(sigma(zt, T=tau), sigma(zs, T=tau))
    
    """
    def __init__(self, alpha: float, temperature: float, hard_criterion: nn.Module = None):
        super().__init__()
        self.T = temperature
        self.alpha = alpha  # Weight for hard loss component
        # beta = 1 - alpha (weight for soft loss component)

        # Hard loss (T=1)
        self.hard_criterion = hard_criterion or nn.CrossEntropyLoss(ignore_index=config.IGNORE_INDEX)
        
        # Soft loss (T=tau)
        self.soft_criterion = nn.KLDivLoss(reduction='mean')

    def forward(self, student_logits, labels, teacher_logits):
        # 1. Hard Loss (Student vs. Ground Truth)
        # This is H(y, sigma(zs, T=1))
        loss_hard = self.hard_criterion(student_logits, labels)
        
        # 2. Soft Loss (Student vs. Teacher)
        # This is H(sigma(zt, T=tau), sigma(zs, T=tau))
        # 
        p_t = F.softmax(teacher_logits / self.T, dim=1)
        log_p_s = F.log_softmax(student_logits / self.T, dim=1)
        
        # Must multiply by (T*T) to scale gradients
        loss_soft = self.soft_criterion(log_p_s, p_t) * (self.T * self.T)
        
        # 3. Total Loss
        # L = alpha * loss_hard + (1 - alpha) * loss_soft
        loss = self.alpha * loss_hard + (1 - self.alpha) * loss_soft
        return loss

# === 2. Feature-Based Loss Helper ===

def calculate_feature_loss(s_feat, t_feat, criterion):
    """
    Calculates the CosineEmbeddingLoss between student and teacher features.
    Uses adaptive average pooling to align feature dimensions. 
    """
    # Flatten features: (B, C, H, W) -> (B, C)
    # Use AdaptiveAvgPool2d to flatten spatial dimensions
    s_feat_flat = F.adaptive_avg_pool2d(s_feat, (1, 1)).flatten(1)
    t_feat_flat = F.adaptive_avg_pool2d(t_feat, (1, 1)).flatten(1)
    
    # Create the target tensor of all '1s' to maximize similarity 
    # Shape must be (Batch_Size,) 
    target_ones = torch.ones(s_feat_flat.shape[0]).to(config.DEVICE)
    
    loss = criterion(s_feat_flat, t_feat_flat, target_ones)
    return loss

# === 3. Main Distillation Training Function ===

def train_distillation():
    print(f"Starting Knowledge Distillation on {config.DEVICE} for {config.EPOCHS} epochs...")
    
    # Check distillation mode
    if not config.USE_RESPONSE_DISTILLATION and not config.USE_FEATURE_DISTILLATION:
        raise ValueError("At least one distillation method must be enabled!")
    
    print(f"Distillation Mode: Response-Based={config.USE_RESPONSE_DISTILLATION}, Feature-Based={config.USE_FEATURE_DISTILLATION}")
    
    # 1. Load Datasets
    train_loader = utils.get_dataloader(config.DATA_PATH, True)
    val_loader = utils.get_dataloader(config.DATA_PATH, False)
    
    # 2. Load Models
    print("Loading models...")
    student_model = StudentModel(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    
    teacher_model = models.segmentation.fcn_resnet50(
        weights=FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    )
    teacher_model = teacher_model.to(config.DEVICE)
    teacher_model.eval() # Teacher is always in eval mode 
    
    # 3. Setup parameters to optimize
    params_to_optimize = [{'params': student_model.parameters()}]
    
    # 4. Setup Response-Based Distillation
    if config.USE_RESPONSE_DISTILLATION:
        print("Enabling Response-Based Distillation...")
        distill_criterion = DistillationLoss(alpha=config.KD_ALPHA, temperature=config.KD_TEMPERATURE)
    else:
        # If only feature-based, still need a criterion for hard loss
        print("Using only hard loss (no response-based distillation)...")
        hard_criterion = nn.CrossEntropyLoss(ignore_index=config.IGNORE_INDEX)
    
    # 5. Setup Feature-Based Distillation
    if config.USE_FEATURE_DISTILLATION:
        print("Enabling Feature-Based Distillation...")
        # Create Feature Extractors
        # Teacher feature extractor
        teacher_return_nodes = {
            'backbone.layer1': 'low',   # Stride 4, 256 channels
            'backbone.layer2': 'mid',   # Stride 8, 512 channels
            'backbone.layer4': 'high',  # Stride 16, 2048 channels
        }
        teacher_feature_extractor = create_feature_extractor(
            teacher_model, teacher_return_nodes
        )
        
        # Define Feature Regressors
        # Student: low=24, mid=40, high=576 
        # Teacher: low=256, mid=512, high=2048
        regressors = nn.ModuleDict({
            'low': nn.Conv2d(24, 256, 1).to(config.DEVICE),
            'mid': nn.Conv2d(40, 512, 1).to(config.DEVICE),
            'high': nn.Conv2d(576, 2048, 1).to(config.DEVICE)
        }).train()
        
        feature_criterion = nn.CosineEmbeddingLoss(reduction='mean')
        params_to_optimize.append({'params': regressors.parameters()})
    
    # 6. Define Optimizer
    optimizer = optim.Adam(params_to_optimize, lr=config.LEARNING_RATE)
    
    best_mIoU = -1.0
    
    # Initialize loss tracking lists
    train_losses_total = []
    train_losses_resp = []
    train_losses_feat = []
    val_mious = []
    
    # 7. Distillation Training Loop
    print("Starting joint training...")
    for epoch in range(config.EPOCHS):
        student_model.train() # Student and regressors are in train mode
        teacher_model.eval()  # Teacher is in eval mode
        
        epoch_loss = 0.0
        epoch_loss_resp = 0.0
        epoch_loss_feat = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS}", leave=False)
        
        for images, targets in progress_bar:
            images = images.to(config.DEVICE)
            targets = targets.to(config.DEVICE)
            
            # --- Teacher Forward (no gradients) ---
            with torch.no_grad():
                if config.USE_RESPONSE_DISTILLATION:
                    teacher_logits = teacher_model(images)['out']
                if config.USE_FEATURE_DISTILLATION:
                    teacher_features = teacher_feature_extractor(images)
            
            # --- Student Forward ---
            if config.USE_FEATURE_DISTILLATION:
                student_logits, student_features = student_model(images, return_features=True)
            else:
                student_logits = student_model(images)
            
            # --- Calculate Losses ---
            total_loss = 0
            
            # --- 1. Response-Based Loss ---
            if config.USE_RESPONSE_DISTILLATION:
                loss_response = distill_criterion(student_logits, targets, teacher_logits)
                total_loss = total_loss + loss_response
                epoch_loss_resp += loss_response.item()
            else:
                # Only hard loss against ground truth
                loss_response = hard_criterion(student_logits, targets)
                total_loss = total_loss + loss_response
                epoch_loss_resp += loss_response.item()
            
            # --- 2. Feature-Based Loss ---
            if config.USE_FEATURE_DISTILLATION:
                # Apply regressors to student features
                s_feat_low = regressors['low'](student_features['low'])
                s_feat_mid = regressors['mid'](student_features['mid'])
                s_feat_high = regressors['high'](student_features['high'])
                
                # Calculate cosine loss for each tap
                loss_f_low = calculate_feature_loss(s_feat_low, teacher_features['low'], feature_criterion)
                loss_f_mid = calculate_feature_loss(s_feat_mid, teacher_features['mid'], feature_criterion)
                loss_f_high = calculate_feature_loss(s_feat_high, teacher_features['high'], feature_criterion)
                
                loss_feature = loss_f_low + loss_f_mid + loss_f_high
                total_loss = total_loss + (config.FEATURE_LOSS_WEIGHT * loss_feature)
                epoch_loss_feat += loss_feature.item()
            
            # --- Backward Pass ---
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            # --- Logging ---
            epoch_loss += total_loss.item()
            postfix_dict = {'total_loss': total_loss.item()}
            if config.USE_RESPONSE_DISTILLATION:
                postfix_dict['resp_loss'] = loss_response.item()
            if config.USE_FEATURE_DISTILLATION:
                postfix_dict['feat_loss'] = loss_feature.item()
            progress_bar.set_postfix(postfix_dict)
            
        # End of epoch logging
        avg_loss = epoch_loss / len(train_loader)
        avg_resp_loss = epoch_loss_resp / len(train_loader)
        avg_feat_loss = epoch_loss_feat / len(train_loader)
        
        train_losses_total.append(avg_loss)
        train_losses_resp.append(avg_resp_loss)
        train_losses_feat.append(avg_feat_loss)
        
        miou = run_evaluation(student_model, val_loader)
        val_mious.append(miou)
        
        log_str = f"Epoch {epoch+1}/{config.EPOCHS} - Avg Total Loss: {avg_loss:.6f}"
        if config.USE_RESPONSE_DISTILLATION:
            log_str += f" (Response: {avg_resp_loss:.6f})"
        if config.USE_FEATURE_DISTILLATION:
            log_str += f" (Feature: {avg_feat_loss:.6f})"
        log_str += f" - Val mIoU: {miou:.6f}"
        print(log_str)

        if (miou > best_mIoU):
            best_mIoU = miou
            torch.save(student_model.state_dict(), f"student_model_distilled_best.pth")

    print("--- Distillation Training Complete ---")
    
    # 8. Plotting Metrics
    plot_dict = {'Total Loss': train_losses_total}
    if config.USE_RESPONSE_DISTILLATION:
        plot_dict['Response Loss'] = train_losses_resp
    if config.USE_FEATURE_DISTILLATION:
        plot_dict['Feature Loss'] = train_losses_feat
    
    utils.plot_metrics(
        plot_dict,
        "Knowledge Distillation Training Losses",
        "Epochs",
        "Loss",
        "distillation_loss.png"
    )
    utils.plot_metrics(
        {'Validation mIoU': val_mious},
        "Distilled Student Validation mIoU",
        "Epochs",
        "mIoU",
        "distillation_miou.png"
    )
    
    torch.save(student_model.state_dict(), "student_model_distilled_final.pth")
    print("Final distilled student model saved as 'student_model_distilled_final.pth'")

if __name__ == "__main__":
    train_distillation()