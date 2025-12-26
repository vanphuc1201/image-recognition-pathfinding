from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

img = Image.open("data/assets/imagen1/human/human_1.png").convert("RGBA")
arr = np.array(img)

# Show alpha channel
plt.imshow(arr[..., 3], cmap="gray")
plt.title("Alpha channel (transparency)")
plt.show()

# Show what the model sees if converted to RGB
plt.imshow(np.array(img.convert("RGB")))
plt.title("What model sees as RGB")
plt.show()