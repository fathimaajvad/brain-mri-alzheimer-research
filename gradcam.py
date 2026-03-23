import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms
from PIL import Image
import os

IMG_SIZE = 224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================
# IMAGE TRANSFORM
# ============================

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE,IMG_SIZE)),
    transforms.ToTensor()
])

# automatically pick MRI image
folder = "dataset/NonDemented"
img_path = os.path.join(folder, os.listdir(folder)[0])

print("Using image:", img_path)

img = Image.open(img_path).convert("RGB")

input_tensor = transform(img).unsqueeze(0).to(device)

# ============================
# LOAD TRAINED MODEL
# ============================

model = models.resnet50()

model.fc = torch.nn.Linear(model.fc.in_features,4)

model.load_state_dict(torch.load("models/ResNet50_best.pth",map_location=device))

model.to(device)
model.eval()

target_layer = model.layer4[-1]

# ============================
# GRAD CAM
# ============================

gradients = []
activations = []

def forward_hook(module,input,output):
    activations.append(output)

def backward_hook(module,grad_in,grad_out):
    gradients.append(grad_out[0])

target_layer.register_forward_hook(forward_hook)
target_layer.register_backward_hook(backward_hook)

# forward pass
output = model(input_tensor)

pred_class = output.argmax()

# backward
model.zero_grad()

output[0,pred_class].backward()

grad = gradients[0]
act = activations[0]

weights = grad.mean(dim=[2,3],keepdim=True)

cam = (weights * act).sum(dim=1).squeeze()

cam = torch.relu(cam).detach().cpu().numpy()

cam = cam / (cam.max()+1e-8)

cam = cv2.resize(cam,(IMG_SIZE,IMG_SIZE))

cam[cam < 0.45] = 0

# ============================
# HEATMAP OVERLAY
# ============================

img_np = cv2.imread(img_path)

img_np = cv2.resize(img_np,(IMG_SIZE,IMG_SIZE))

heatmap = cv2.applyColorMap(np.uint8(255*cam),cv2.COLORMAP_JET)

overlay = cv2.addWeighted(img_np,0.6,heatmap,0.4,0)

plt.imshow(overlay[:,:,::-1])
plt.title("Grad-CAM Brain Attention")
plt.axis("off")

plt.savefig("results/gradcam_resnet.png")

plt.show()