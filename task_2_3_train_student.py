# task_2_3_train_student.py

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

# Import the student model definition
from task_2_2_student_model import StudentModel, run_evaluation

import config
import utils

def train():
    """
    Main training function.
    """
    print(f"Starting standard training on {config.DEVICE} for {config.EPOCHS} epochs...")
    
    # 1. Load Dataset
    train_loader = utils.get_dataloader(config.DATA_PATH, train_set=True)
    val_loader = utils.get_dataloader(config.DATA_PATH, train_set=False)
    
    # 2. Load Student Model
    model = StudentModel(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    
    # 3. Define Loss and Optimizer
    # Use standard Cross Entropy Loss, ignoring the boundary index 
    criterion = nn.CrossEntropyLoss(ignore_index=config.IGNORE_INDEX)
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    train_losses = []
    val_mious = []
    best_mIoU = -1.0
    
    # 4. Training Loop
    for epoch in range(config.EPOCHS):
        model.train()  # Set model to training mode
        epoch_loss = 0.0
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS}", leave=False)
        
        for images, targets in progress_bar:
            images = images.to(config.DEVICE)
            targets = targets.to(config.DEVICE)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            # By default, model returns only logits
            outputs = model(images)
            
            # Calculate loss
            loss = criterion(outputs, targets)
            
            # Backward pass and optimize
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())
            
        avg_epoch_loss = epoch_loss / len(train_loader)

        train_losses.append(avg_epoch_loss)
        mIoU = run_evaluation(model, val_loader)
        val_mious.append(mIoU)
        print(f"Epoch {epoch+1}/{config.EPOCHS} - Average Training Loss: {avg_epoch_loss:.6f}, Validation mIoU: {mIoU:.6f}")
        
        # Save the best model so far
        if (mIoU > best_mIoU):
            best_mIoU = mIoU
            torch.save(model.state_dict(), f"student_model_best.pth")

    utils.plot_metrics(
        {'Training Loss': train_losses},
        "Standard Training Training Losses",
        "Epochs",
        "Loss",
        "standard_loss.png"
    )
    utils.plot_metrics(
        {'Validation mIoU': val_mious},
        "Standard Student Validation mIoU",
        "Epochs",
        "mIoU",
        "standard_miou.png"
    )

    print("--- Standard Training Complete ---")
    torch.save(model.state_dict(), "student_model_final.pth")
    print("Final student model saved as 'student_model_final.pth'")

if __name__ == "__main__":
    train()