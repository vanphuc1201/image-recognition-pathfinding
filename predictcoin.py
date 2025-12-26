import torch
from torchvision import transforms
from PIL import Image
from train_coin import SimpleCNN  # same model definition

# ====== Config ======
model_path = "coin_vs_others.pth"
image_path = "coin.png"  # replace with your cell image path

# ====== Load Model ======
model = SimpleCNN()
model.load_state_dict(torch.load(model_path, map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((128, 128)),  # resize to CNN input
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ====== Load Image ======
img = Image.open(image_path).convert("RGB")
x = transform(img).unsqueeze(0)  # shape: (1, 3, 128, 128)

# ====== Predict ======
with torch.no_grad():
    outputs = model(x)
    pred = torch.argmax(outputs, 1).item()

label_map = {1: "coin", 0: "not_coin"}  # ensure same order as training dataset
print("Predicted:", label_map[pred])
