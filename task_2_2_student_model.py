# task_2_2_student_model.py

import torch
import time
from torch import nn
from torch.nn import functional as F
from collections.abc import Sequence

import torchvision.models as models
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.models import MobileNet_V3_Small_Weights
import torchinfo

import argparse
from torchmetrics import JaccardIndex
from tqdm import tqdm
from torchvision.models.segmentation import FCN_ResNet50_Weights

import config
import utils


# === 1. Lightweight ASPP Implementation ===
class ASPPConv(nn.Sequential):
    """Depthwise separable ASPP convolution for reduced parameters"""
    def __init__(self, in_channels: int, out_channels: int, dilation: int) -> None:
        modules = [
            # Depthwise convolution
            nn.Conv2d(in_channels, in_channels, 3, padding=dilation, dilation=dilation, 
                     groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(),
            # Pointwise convolution
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        ]
        super().__init__(*modules)

class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        return F.interpolate(x, size=size, mode="bilinear", align_corners=False)

class ASPP(nn.Module):
    def __init__(self, in_channels: int, atrous_rates: Sequence[int], out_channels: int = 128) -> None:
        super().__init__()
        modules = []
        # 1x1 convolution branch
        modules.append(
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), 
                         nn.BatchNorm2d(out_channels), nn.ReLU())
        )
        # Atrous convolution branches
        rates = tuple(atrous_rates)
        for rate in rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))

        # Global pooling branch
        modules.append(ASPPPooling(in_channels, out_channels))

        self.convs = nn.ModuleList(modules)

        # Project concatenated features (use depthwise separable for efficiency)
        concat_channels = len(self.convs) * out_channels
        self.project = nn.Sequential(
            # Depthwise
            nn.Conv2d(concat_channels, concat_channels, 1, groups=concat_channels, bias=False),
            nn.BatchNorm2d(concat_channels),
            nn.ReLU(),
            # Pointwise
            nn.Conv2d(concat_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Dropout(0.3), # Reduced dropout for better distillation
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _res = []
        for conv in self.convs:
            _res.append(conv(x))
        res = torch.cat(_res, dim=1)
        return self.project(res)

# === 2. Student Model Implementation ===

class StudentModel(nn.Module):
    """
    Lightweight student segmentation model optimized for knowledge distillation.
    Uses MobileNetV3-Small backbone with efficient ASPP head (<2M parameters).
    """
    def __init__(self, num_classes: int = 21):
        super().__init__()
        
        # 1. Load the MobileNetV3-Small backbone
        backbone = models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
        
        # 2. Define the exact node names for feature extraction
        return_nodes = {
            'features.2': 'low',    # 24 channels, stride 4
            'features.4': 'mid',    # 40 channels, stride 8
            'features.12': 'high',  # 576 channels, stride 16
        }
        
        # 3. Create the feature extractor
        self.backbone = create_feature_extractor(backbone, return_nodes=return_nodes)
        
        # 4. Define the ASPP head (reduced to 96 channels for efficiency)
        # The 'high' tap (features.12) has 576 channels 
        # Use 3 atrous rates instead of 4 to reduce parameters
        self.aspp = ASPP(in_channels=576, atrous_rates=(6, 12, 18), out_channels=96)
        
        # 5. Define the decoder (using the 'low' skip connection, reduced to 32 channels)
        # The 'low' tap (features.2) has 24 channels 
        low_channels = 24
        self.skip_conv = nn.Sequential(
            nn.Conv2d(low_channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        
        # 6. Define the final classifier (depthwise separable for efficiency)
        # Input channels = 96 (from ASPP) + 32 (from skip) = 128
        combined_channels = 96 + 32
        self.classifier = nn.Sequential(
            # Depthwise separable conv
            nn.Conv2d(combined_channels, combined_channels, kernel_size=3, padding=1, 
                     groups=combined_channels, bias=False),
            nn.BatchNorm2d(combined_channels),
            nn.ReLU(),
            nn.Conv2d(combined_channels, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # Final prediction layer
            nn.Conv2d(128, num_classes, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, return_features: bool = False):
        """
        Forward pass.
        'return_features' enables feature extraction for knowledge distillation.
        """
        input_shape = x.shape[-2:]
        
        # 1. Get features from the backbone
        features = self.backbone(x)
        
        # 2. Process 'high' features with ASPP
        # 'high' has stride 16
        context_map = self.aspp(features['high'])
        
        # 3. Upsample context map to match 'low' features (stride 4)
        low_shape = features['low'].shape[-2:]
        context_map_upsampled = F.interpolate(
            context_map, 
            size=low_shape, 
            mode="bilinear", 
            align_corners=False
        )
        
        # 4. Process 'low' skip features
        skip_features = self.skip_conv(features['low'])
        
        # 5. Concatenate and classify
        combined_features = torch.cat([context_map_upsampled, skip_features], dim=1)
        logits = self.classifier(combined_features)
        
        # 6. Upsample final logits to original input size
        logits = F.interpolate(
            logits, 
            size=input_shape, 
            mode="bilinear", 
            align_corners=False
        )
        
        if return_features:
            return logits, features
        
        return logits

# === 3. Evaluation Function ===

def run_evaluation(model, dataloader):
    """
    Evaluates the model on the validation set and returns the mIoU.
    """
    start_time = time.time()
    model.eval()
    miou_metric = JaccardIndex(
        task="multiclass",
        num_classes=config.NUM_CLASSES,
        ignore_index=config.IGNORE_INDEX,
        average="macro"
    ).to(config.DEVICE)

    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc="Validation", leave=False):
            images = images.to(config.DEVICE)
            targets = targets.to(config.DEVICE)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            miou_metric.update(preds, targets)

    miou = miou_metric.compute()
    model.train() # Set model back to training mode
    end_time = time.time()
    #time per image
    time_taken = (end_time - start_time) / len(dataloader)
    print(f"Time per image: {time_taken:.2f} seconds")
    return miou.item()

def evaluate_student_model(model_path: str):
    """
    Loads a student model from a .pth file and evaluates its mIoU
    on the PASCAL VOC 2012 validation set.
    """
    print(f"Starting evaluation of model: {model_path}")
    print(f"Using device: {config.DEVICE}")
    
    # 1. Load Dataset
    val_loader = utils.get_dataloader(config.DATA_PATH, False)
    
    # 2. Load Student Model from file
    print("Loading StudentModel architecture...")
    model = StudentModel(num_classes=config.NUM_CLASSES)
    
    print(f"Loading weights from {model_path}...")
    # Load the state dictionary, mapping to the correct device
    model.load_state_dict(torch.load(model_path, map_location=config.DEVICE))
    model = model.to(config.DEVICE)
    
    # 3. Run Evaluation
    mean_iou = run_evaluation(model, val_loader)
            
    print("\n--- Evaluation Complete ---")
    print(f"Model File: {model_path}")
    print(f"Mean IoU (mIoU): {mean_iou:.6f}")

def visualize_models(student_model_path: str, num_samples: int = 4):
    """
    Creates visualization comparing teacher and student model predictions.
    """
    print(f"Creating segmentation overlay visualization...")
    print(f"Using device: {config.DEVICE}")
    
    # 1. Load Dataset
    val_loader = utils.get_dataloader(config.DATA_PATH, False)
    
    # 2. Load Teacher Model
    print("Loading teacher model (FCN-ResNet50)...")
    teacher_model = models.segmentation.fcn_resnet50(
        weights=FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    )
    teacher_model = teacher_model.to(config.DEVICE)
    teacher_model.eval()
    
    # 3. Load Student Model
    print("Loading student model...")
    student_model = StudentModel(num_classes=config.NUM_CLASSES)
    student_model.load_state_dict(torch.load(student_model_path, map_location=config.DEVICE))
    student_model = student_model.to(config.DEVICE)
    student_model.eval()
    
    # 4. Generate visualization
    utils.visualize_segmentation_overlay(
        teacher_model, 
        student_model, 
        val_loader, 
        num_samples=num_samples,
        save_path='segmentation_overlay_comparison.png'
    )

# === 4. Test Build Function ===

def test_model_build():
    """
    Runs the original build test to verify shapes.
    """
    print("Testing StudentModel implementation...")
    
    model = StudentModel(num_classes=21).to(config.DEVICE)
    model.eval()
    
    dummy_input = torch.randn(2, 3, 512, 512).to(config.DEVICE)
    print(f"Input shape: {dummy_input.shape}")
    
    # --- Test standard forward pass ---
    with torch.no_grad():
        output_logits = model(dummy_input)
    print(f"Output logits shape (standard): {output_logits.shape}")
    assert output_logits.shape == (2, 21, 512, 512)
    
    # --- Test forward pass with feature return ---
    with torch.no_grad():
        logits, features = model(dummy_input, return_features=True)
    
    print(f"Output logits shape (features): {logits.shape}")
    print("Returned features:")
    for name, tensor in features.items():
        print(f"  - '{name}': {tensor.shape}")
        
    assert features['low'].shape == (2, 24, 64, 64)
    assert features['mid'].shape == (2, 40, 32, 32)
    assert features['high'].shape == (2, 576, 16, 16)
    
    print("\nStudentModel test passed successfully.")

    torchinfo.summary(model, input_size=dummy_input.shape)

    # --- ONNX Export (using eval model) ---
    torch.onnx.export(
        model, # model in eval mode
        dummy_input,
        "student_model_ce.onnx",
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "size"}, "output": {0: "size"}},
    )
    print("\nModel successfully exported to ONNX.")


# === 5. Main Execution Block ===

if __name__ == "__main__":
    # Use argparse to select mode
    parser = argparse.ArgumentParser(
        description="Student Model - Build, Test, or Evaluate"
    )
    
    parser.add_argument(
        '--test-build', 
        action='store_true', 
        help="Run a simple test build to check model shapes."
    )
    
    parser.add_argument(
        '--evaluate', 
        action='store_true', 
        help="Evaluate a trained model file on the validation set."
    )
    
    parser.add_argument(
        '--visualize', 
        action='store_true', 
        help="Create segmentation overlay visualization comparing teacher and student models."
    )
    
    parser.add_argument(
        '--model-file', 
        type=str, 
        default=None, 
        help="Path to the .pth model file to evaluate (e.g., 'student_model_final.pth')."
    )
    
    parser.add_argument(
        '--num-samples', 
        type=int, 
        default=4, 
        help="Number of samples to visualize (default: 4)."
    )
    
    args = parser.parse_args()
    
    if args.test_build:
        test_model_build()
    elif args.evaluate:
        if args.model_file is None:
            parser.error("--evaluate flag requires the --model-file argument.")
        evaluate_student_model(args.model_file)
    elif args.visualize:
        if args.model_file is None:
            parser.error("--visualize flag requires the --model-file argument.")
        visualize_models(args.model_file, args.num_samples)
    else:
        print("No action specified. Please use one of the following:")
        print("  python task_2_2_student_model.py --test-build")
        print("  python task_2_2_student_model.py --evaluate --model-file <path_to_model.pth>")
        print("  python task_2_2_student_model.py --visualize --model-file <path_to_model.pth> [--num-samples N]")
