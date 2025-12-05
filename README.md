# Semantic Segmentation with Knowledge Distillation

A PyTorch implementation of knowledge distillation for semantic segmentation, transferring knowledge from a large teacher model (FCN-ResNet50) to a lightweight student model (MobileNetV3-Small).

## Features

- **Teacher Model**: FCN-ResNet50 pretrained on COCO with VOC labels
- **Student Model**: Lightweight MobileNetV3-Small with efficient ASPP head
- **Knowledge Distillation**: Response-based and feature-based distillation
- **Efficient Architecture**: Student model <2M parameters with depthwise separable convolutions
- **PASCAL VOC 2012**: Trained and evaluated on standard segmentation benchmark

## Architecture

### Teacher
- FCN-ResNet50 backbone
- Pretrained on COCO, fine-tuned for VOC segmentation

### Student
- MobileNetV3-Small backbone
- Lightweight ASPP with depthwise separable convolutions
- Skip connections from low-level features
- <2M total parameters

## Knowledge Distillation

1. **Response-Based Distillation**: KL divergence between teacher and student logits with temperature scaling
2. **Feature-Based Distillation**: Cosine similarity loss on intermediate feature maps at multiple scales

## Usage

### Evaluate Teacher Model

```bash
python task_2_1_evaluate_teacher.py
```

### Train Student (Standard)

```bash
python task_2_3_train_student.py
```

### Train Student (Knowledge Distillation)

```bash
python task_2_4_knowledge_distillation.py
```

### Evaluate Student

```bash
python task_2_2_student_model.py --evaluate --model-file student_model_distilled_best.pth
```

### Visualize Results

```bash
python task_2_2_student_model.py --visualize --model-file student_model_distilled_best.pth
```

## Configuration

Edit `config.py` to adjust:
- Distillation mode (response/feature/both)
- Temperature and alpha parameters
- Learning rate and batch size
- Number of epochs

## Requirements

- PyTorch >= 1.12
- torchvision
- torchmetrics
- torchinfo
- matplotlib
- numpy

