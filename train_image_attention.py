import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'  # Add this line first

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from pathlib import Path
import base64, zlib, pickle
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import random
from PIL import Image

# ====== Enhanced Config ======
data_dir = Path("data/assets/imagen1")
image_size = (64, 64)
batch_size = 8
epochs = 30
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ====== Lightweight Attention Model ======
class LightweightAttentionCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, padding=1),
            nn.BatchNorm2d(12),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.1),
            
            nn.Conv2d(12, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.1),
            
            nn.Conv2d(24, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        
        self.attention = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 4 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        features = self.features(x)
        attention_weights = self.attention(features)
        attended_features = features * attention_weights
        x = self.classifier(attended_features)
        return x

# ====== Background Augmentation ======
class BackgroundAugmentation:
    def __init__(self, apply_prob=0.6):
        self.apply_prob = apply_prob
        self.background_colors = [
            (200, 200, 200), (150, 150, 150), (100, 100, 100),
            (50, 50, 50), (240, 240, 240), (180, 180, 180)
        ]
    
    def __call__(self, img):
        if random.random() < self.apply_prob:
            if img.mode != 'RGBA':
                img = img.convert('RGBA')
            
            bg_color = random.choice(self.background_colors)
            background = Image.new('RGBA', img.size, bg_color + (255,))
            background.paste(img, (0, 0), img)
            return background.convert('RGB')
        return img

# ====== Transforms ======
train_transform = transforms.Compose([
    transforms.Resize(image_size),
    BackgroundAugmentation(apply_prob=0.6),
    transforms.RandomHorizontalFlip(p=0.2),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.RandomRotation(5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(image_size),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ====== Focal Loss ======
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = (1 - pt) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            focal_loss = self.alpha[targets] * focal_loss
            
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

# ====== Data Split ======
def create_balanced_datasets(data_dir, train_transform, val_transform, val_split=0.2):
    full_dataset = datasets.ImageFolder(root=data_dir)
    
    class_counts = []
    for class_idx in range(len(full_dataset.classes)):
        class_dir = data_dir / full_dataset.classes[class_idx]
        class_counts.append(len(list(class_dir.glob("*.*"))))
    
    train_size = int((1 - val_split) * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])
    
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform
    
    return train_dataset, val_dataset, class_counts

# ====== Training Function ======
def train_lightweight_model():
    # Create datasets
    train_dataset, val_dataset, class_counts = create_balanced_datasets(data_dir, train_transform, val_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    num_classes = len(train_dataset.dataset.classes)
    model = LightweightAttentionCNN(num_classes=num_classes).to(device)
    
    # Calculate model size
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")
    print(f"Estimated model size: {(param_count * 4) / (1024*1024):.2f} MB")
    
    # Class weights
    class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
    class_weights = class_weights / class_weights.sum() * num_classes
    
    criterion = FocalLoss(alpha=class_weights.to(device), gamma=2)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    print(f"Training on {len(train_dataset)} images, validating on {len(val_dataset)} images")
    print(f"Classes: {train_dataset.dataset.classes}")
    print(f"Class distribution: {dict(zip(train_dataset.dataset.classes, class_counts))}")
    
    best_val_acc = 0
    best_blob = None
    patience = 5
    patience_counter = 0
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            train_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
        
        train_acc = 100 * train_correct / train_total
        
        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0, 0, 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
        
        val_acc = 100 * val_correct / val_total
        scheduler.step()
        
        print(f"Epoch [{epoch+1}/{epochs}]")
        print(f"  Train Loss: {train_loss/len(train_loader):.4f}  Acc: {train_acc:.2f}%")
        print(f"  Val Loss: {val_loss/len(val_loader):.4f}  Acc: {val_acc:.2f}%")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            model_data = {
                'state_dict': model.state_dict(),
                'class_to_idx': train_dataset.dataset.class_to_idx,
                'classes': train_dataset.dataset.classes,
                'num_classes': num_classes,
                'input_size': image_size
            }
            
            # Compress with high level
            compressed_data = zlib.compress(pickle.dumps(model_data), level=9)
            blob = base64.b64encode(compressed_data).decode()
            
            size_mb = len(blob) / (1024 * 1024)
            print(f"  New best model! Size: {size_mb:.2f} MB")
            
            if size_mb <= 2.0:
                best_blob = blob
                print(f"  Model under 2MB - saved!")
            else:
                print(f"  Model too large, will try to reduce in final save")
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break
    
    # Final save attempt
    if best_blob is None:
        print("Creating final compressed model...")
        model_data = {
            'state_dict': model.state_dict(),
            'class_to_idx': train_dataset.dataset.class_to_idx,
            'classes': train_dataset.dataset.classes,
            'num_classes': num_classes,
            'input_size': image_size
        }
        compressed_data = zlib.compress(pickle.dumps(model_data), level=9)
        best_blob = base64.b64encode(compressed_data).decode()
        
        size_mb = len(best_blob) / (1024 * 1024)
        print(f"Final model size: {size_mb:.2f} MB")
    
    # Save to file
    with open("model_blob.txt", "w") as f:
        f.write(best_blob)
    
    print(f"\nTraining completed!")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Final model size: {len(best_blob) / (1024 * 1024):.2f} MB")
    
    return best_blob, best_val_acc

if __name__ == "__main__":
    best_blob, best_acc = train_lightweight_model()