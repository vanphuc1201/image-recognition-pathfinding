import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from pathlib import Path
import base64, zlib, pickle

# ====== Config ======
data_dir = Path("data/assets/imagen1")  # folder with all 21 subfolders
save_path = "coin_vs_others.pth"
image_size = (128, 128)
batch_size = 16
epochs = 20
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ====== Transform ======
transform = transforms.Compose([
    transforms.Resize((128, 128)),  # resize to CNN input
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ====== Wrap ImageFolder to relabel ======
class CoinBinaryDataset(Dataset):
    def __init__(self, root, transform=None):
        self.base_dataset = datasets.ImageFolder(root=root, transform=transform)
        self.classes = ["not_coin", "coin"]  # our binary classes
        self.class_to_idx = {"not_coin": 0, "coin": 1}

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, original_label = self.base_dataset[idx]
        original_class = self.base_dataset.classes[original_label]

        # relabel: coin -> 1, all others -> 0
        label = 1 if original_class == "coin" else 0
        return img, label


# ====== Dataset & Dataloader ======
dataset = CoinBinaryDataset(data_dir, transform)
dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# ====== Model ======
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)  # only 2 outputs: not_coin, coin
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


# ====== Training ======
model = SimpleCNN().to(device)
class_counts = torch.tensor([480, 25], dtype=torch.float)
class_weights = 1.0 / class_counts
class_weights = class_weights / class_weights.sum()  # normalize to sum=1
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
optimizer = optim.Adam(model.parameters(), lr=1e-3)

if __name__ == "__main__":
    print(f"Training on {len(dataset)} images (binary: coin vs not_coin)")

    for epoch in range(epochs):
        model.train()
        total_loss, correct, total = 0, 0, 0

        for inputs, labels in dataloader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        acc = 100 * correct / total
        print(f"Epoch [{epoch+1}/{epochs}] Loss: {total_loss/len(dataloader):.4f}  Acc: {acc:.2f}%")

    model_data = model.state_dict()

    # Compress + encode to base64
    blob = base64.b64encode(zlib.compress(pickle.dumps(model_data))).decode()

    with open("model_blob.txt", "w") as f:
        f.write(blob)