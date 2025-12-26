import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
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
image_size = (128, 128)
batch_size = 8
epochs = 25
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ====== Enhanced Data Augmentation ======
train_transform = transforms.Compose([
    transforms.Resize((64, 64)),  # Smaller input size
    transforms.Resize((60, 60)),
    transforms.RandomHorizontalFlip(p=0.2),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((64, 64)),  # Smaller input size
    transforms.Resize((60, 60)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ====== FIXED Model Architecture ======
class LightweightCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.1),
            
            # Block 2
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.1),
            
            # Block 3
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Dropout(0.2),
            
            # Block 4
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)      # FIXED: was self.conv_layers
        x = self.classifier(x)    # FIXED: was self.fc_layers
        return x

# ====== Data Split and Class Balancing ======
def create_balanced_datasets(data_dir, floor_dir, train_transform, val_transform, val_split=0.2):
    full_dataset = ObjectWithFloorDataset(root_dir=data_dir, floor_dir=floor_dir)

    train_size = int((1 - val_split) * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    # Apply transforms separately
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform

    # Class counts
    class_counts = []
    for class_idx in range(len(full_dataset.dataset.classes)):
        class_dir = Path(data_dir) / full_dataset.dataset.classes[class_idx]
        class_counts.append(len(list(class_dir.glob("*.*"))))

    return train_dataset, val_dataset, class_counts

# ====== Focal Loss for Class Imbalance ======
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
        
class ObjectWithFloorDataset(Dataset):
    def __init__(self, root_dir, floor_dir, transform=None):
        """
        root_dir: folder with subfolders for each class (e.g. coin/, gem/)
        floor_dir: folder with various floor texture images
        transform: torchvision transform to apply after blending
        """
        self.dataset = datasets.ImageFolder(root=root_dir)
        self.floor_images = list(Path(floor_dir).glob("*.*"))
        self.transform = transform

        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        floor_path = random.choice(self.floor_images)
        floor_img = Image.open(floor_path).convert("RGB").resize(img.size)

        # Convert to numpy arrays
        img_arr = np.array(img.convert("RGB"))
        floor_arr = np.array(floor_img)

        # Create a mask where the object image is pure white
        brightness = img_arr.mean(axis=2)
        var = img_arr.var(axis=2)

        mask = (brightness > 245) & (var < 5)

        # Replace white pixels with floor
        img_arr[mask] = floor_arr[mask]

        # Convert back to PIL image
        blended = Image.fromarray(img_arr)

        if self.transform:
            blended = self.transform(blended)

        return blended, label

if __name__ == "__main__":
    # Create datasets
    floor_dir = Path("data/assets/imagen1/floor")  # <-- Your folder with floor textures
    train_dataset, val_dataset, class_counts = create_balanced_datasets(
        data_dir, floor_dir, train_transform, val_transform
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    num_classes = len(train_dataset.dataset.classes)
    model = LightweightCNN(num_classes=num_classes).to(device)
    
    # Calculate model size
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")
    print(f"Estimated model size: {(param_count * 4) / (1024*1024):.2f} MB")
    
    # Enhanced class weighting
    class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
    class_weights = class_weights / class_weights.sum() * num_classes
    
    # Use Focal Loss for better handling of class imbalance
    criterion = FocalLoss(alpha=class_weights.to(device), gamma=2)
    
    # Enhanced optimizer with learning rate scheduling
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    print(f"Training on {len(train_dataset)} images, validating on {len(val_dataset)} images")
    print(f"Classes: {train_dataset.dataset.classes}")
    print(f"Class distribution: {dict(zip(train_dataset.dataset.classes, class_counts))}")
    
    best_val_acc = 0
    best_blob = None
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss, train_correct, train_total = 0, 0, 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)
        
        train_acc = 100 * train_correct / train_total
        
        # Validation phase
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
        print(f"  LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            model_data = {
                'state_dict': model.state_dict(),
                'class_to_idx': train_dataset.dataset.class_to_idx,
                'classes': train_dataset.dataset.classes,
                'num_classes': num_classes
            }
            
            # Compress and save
            compressed_data = zlib.compress(pickle.dumps(model_data))
            blob = base64.b64encode(compressed_data).decode()
            best_blob = blob
            
            # Check size
            size_mb = len(blob) / (1024 * 1024)
            print(f"  New best model! Size: {size_mb:.2f} MB")
    
    # Print final results
    print(f"\nBest Validation Accuracy: {best_val_acc:.2f}%")
    
    # Save to file
    with open("model_blob.txt", "w") as f:
        f.write(best_blob)