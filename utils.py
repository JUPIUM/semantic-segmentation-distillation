import config
import torchvision.datasets as datasets
import torchvision.transforms as T
from torch.utils.data import DataLoader
from typing import Tuple
import matplotlib.pyplot as plt
import torch
import numpy as np
from PIL import Image

def plot_metrics(metrics_dict, title, xlabel, ylabel, save_path):
    """
    Plots one or more metrics over epochs.
    
    Args:
        metrics_dict (dict): A dictionary where keys are metric names (str)
                             and values are lists of metric values per epoch.
        title (str): The title of the plot.
        xlabel (str): The label for the x-axis.
        ylabel (str): The label for the y-axis.
        save_path (str): The path to save the plot image.
    """
    plt.figure(figsize=(10, 6))
    for name, values in metrics_dict.items():
        plt.plot(range(1, len(values) + 1), values, label=name)
    
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()
    print(f"Plot saved to {save_path}")

class JointTransform:
    def __init__(self, size: Tuple[int, int], mean: list, std: list):
        self.image_transform = T.Compose([
            T.Resize(size, interpolation=T.InterpolationMode.BILINEAR),
            T.CenterCrop(size),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
    def __call__(self, image, target):
        image = self.image_transform(image)
        target = T.functional.to_tensor(target) * 255
        target = T.functional.resize(target, config.IMAGE_SIZE, interpolation=T.InterpolationMode.NEAREST)
        target = T.functional.center_crop(target, config.IMAGE_SIZE)
        target = target.squeeze(0).long()
        return image, target

def get_dataloader(data_path: str, train_set: bool) -> DataLoader:
    image_set_str='val'
    if train_set:
        image_set_str='train'
    joint_transformer = JointTransform(config.IMAGE_SIZE, config.IMAGE_MEAN, config.IMAGE_STD)
    dataset_train = datasets.VOCSegmentation(
        root=data_path, year='2012', image_set=image_set_str, download=False,
        transforms=lambda img, msk: joint_transformer(img, msk)
    )
    train_loader = DataLoader(
        dataset_train, batch_size=config.BATCH_SIZE, shuffle=train_set,
        num_workers=config.NUM_WORKERS, pin_memory=True, drop_last=True
    )
    print(f"Loaded {image_set_str} dataset with {len(dataset_train)} images.")
    return train_loader

def visualize_segmentation_overlay(teacher_model, student_model, dataloader, num_samples=4, save_path='segmentation_overlay.png'):
    """
    Visualizes segmentation masks overlayed on original images for ground truth, teacher, and student models.
    
    Args:
        teacher_model: The teacher segmentation model (e.g., FCN-ResNet50)
        student_model: The student segmentation model
        dataloader: DataLoader providing validation images
        num_samples (int): Number of samples to visualize
        save_path (str): Path to save the visualization
    """
    # VOC color palette for 21 classes
    voc_palette = np.array([
        [0, 0, 0],        # 0: background
        [128, 0, 0],      # 1: aeroplane
        [0, 128, 0],      # 2: bicycle
        [128, 128, 0],    # 3: bird
        [0, 0, 128],      # 4: boat
        [128, 0, 128],    # 5: bottle
        [0, 128, 128],    # 6: bus
        [128, 128, 128],  # 7: car
        [64, 0, 0],       # 8: cat
        [192, 0, 0],      # 9: chair
        [64, 128, 0],     # 10: cow
        [192, 128, 0],    # 11: dining table
        [64, 0, 128],     # 12: dog
        [192, 0, 128],    # 13: horse
        [64, 128, 128],   # 14: motorbike
        [192, 128, 128],  # 15: person
        [0, 64, 0],       # 16: potted plant
        [128, 64, 0],     # 17: sheep
        [0, 192, 0],      # 18: sofa
        [128, 192, 0],    # 19: train
        [0, 64, 128],     # 20: tv/monitor
    ], dtype=np.uint8)
    
    teacher_model.eval()
    student_model.eval()
    
    images_list = []
    targets_list = []
    teacher_preds_list = []
    student_preds_list = []
    
    with torch.no_grad():
        for images, targets in dataloader:
            images = images.to(config.DEVICE)
            targets = targets.to(config.DEVICE)
            
            # Get teacher predictions
            teacher_outputs = teacher_model(images)
            if isinstance(teacher_outputs, dict):
                teacher_outputs = teacher_outputs['out']
            teacher_preds = torch.argmax(teacher_outputs, dim=1)
            
            # Get student predictions
            student_outputs = student_model(images)
            student_preds = torch.argmax(student_outputs, dim=1)
            
            images_list.append(images.cpu())
            targets_list.append(targets.cpu())
            teacher_preds_list.append(teacher_preds.cpu())
            student_preds_list.append(student_preds.cpu())
            
            if len(images_list) * images.shape[0] >= num_samples:
                break
    
    # Concatenate all batches
    all_images = torch.cat(images_list, dim=0)[:num_samples]
    all_targets = torch.cat(targets_list, dim=0)[:num_samples]
    all_teacher_preds = torch.cat(teacher_preds_list, dim=0)[:num_samples]
    all_student_preds = torch.cat(student_preds_list, dim=0)[:num_samples]
    
    # Create visualization with 4 columns
    fig, axes = plt.subplots(num_samples, 4, figsize=(20, 5 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)
    
    for idx in range(num_samples):
        # Denormalize image
        img = all_images[idx].numpy().transpose(1, 2, 0)
        img = img * np.array(config.IMAGE_STD) + np.array(config.IMAGE_MEAN)
        img = np.clip(img, 0, 1)
        
        # Get masks
        gt_mask = all_targets[idx].numpy()
        teacher_mask = all_teacher_preds[idx].numpy()
        student_mask = all_student_preds[idx].numpy()
        
        # Create colored masks (replace ignore_index with background)
        gt_mask_clean = np.where(gt_mask == config.IGNORE_INDEX, 0, gt_mask)
        gt_colored = voc_palette[gt_mask_clean]
        teacher_colored = voc_palette[teacher_mask]
        student_colored = voc_palette[student_mask]
        
        # Original image
        axes[idx, 0].imshow(img)
        axes[idx, 0].set_title('Original Image' if idx == 0 else '')
        axes[idx, 0].axis('off')
        
        # Ground truth overlay
        axes[idx, 1].imshow(img)
        axes[idx, 1].imshow(gt_colored / 255.0, alpha=0.5)
        axes[idx, 1].set_title('Ground Truth' if idx == 0 else '')
        axes[idx, 1].axis('off')
        
        # Teacher prediction overlay
        axes[idx, 2].imshow(img)
        axes[idx, 2].imshow(teacher_colored / 255.0, alpha=0.5)
        axes[idx, 2].set_title('Teacher (ResNet50-FCN)' if idx == 0 else '')
        axes[idx, 2].axis('off')
        
        # Student prediction overlay
        axes[idx, 3].imshow(img)
        axes[idx, 3].imshow(student_colored / 255.0, alpha=0.5)
        axes[idx, 3].set_title('Student (MobileNetV3)' if idx == 0 else '')
        axes[idx, 3].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Segmentation overlay visualization saved to {save_path}")