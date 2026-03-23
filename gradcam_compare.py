import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import models, transforms
from PIL import Image

IMG_SIZE = 224
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor()
])

# automatically pick MRI image
folder = "dataset/NonDemented"
img_path = os.path.join(folder, os.listdir(folder)[0])

print("Using MRI:", img_path)

img = Image.open(img_path).convert("RGB")
input_tensor = transform(img).unsqueeze(0).to(device)


# ----------------------------
# MODEL LOADER
# ----------------------------

def load_model(name):

    if name == "ResNet50":

        model = models.resnet50()
        model.fc = torch.nn.Linear(model.fc.in_features, 4)
        target_layer = model.layer4[-1]

    elif name == "VGG16":

        model = models.vgg16()
        model.classifier[6] = torch.nn.Linear(4096,4)
        target_layer = model.features[-1]

    else:

        model = models.efficientnet_b0()
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features,4)
        target_layer = model.features[-1]

    model.load_state_dict(torch.load(f"models/{name}_best.pth", map_location=device))

    model.to(device)
    model.eval()

    return model, target_layer


# ----------------------------
# GRAD CAM
# ----------------------------

def generate_gradcam(model, target_layer):

    gradients = []
    activations = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0])

    target_layer.register_forward_hook(forward_hook)
    target_layer.register_backward_hook(backward_hook)

    output = model(input_tensor)

    pred_class = output.argmax()

    model.zero_grad()
    output[0,pred_class].backward()

    grad = gradients[0]
    act = activations[0]

    weights = grad.mean(dim=[2,3], keepdim=True)

    cam = (weights * act).sum(dim=1).squeeze()

    cam = torch.relu(cam).detach().cpu().numpy()

    cam = cam / (cam.max() + 1e-8)

    cam = cv2.resize(cam,(IMG_SIZE,IMG_SIZE))

    # remove background noise
    cam[cam < 0.45] = 0

    return cam


# ----------------------------
# VISUALIZE
# ----------------------------

models_list = ["ResNet50","VGG16","EfficientNetB0"]

plt.figure(figsize=(12,4))

for i,name in enumerate(models_list):

    model, target_layer = load_model(name)

    cam = generate_gradcam(model,target_layer)

    img_np = cv2.imread(img_path)
    img_np = cv2.resize(img_np,(IMG_SIZE,IMG_SIZE))

    heatmap = cv2.applyColorMap(np.uint8(255*cam), cv2.COLORMAP_JET)

    superimposed = cv2.addWeighted(img_np,0.6,heatmap,0.4,0)

    plt.subplot(1,3,i+1)
    plt.imshow(superimposed[:,:,::-1])
    plt.title(name)
    plt.axis("off")

plt.tight_layout()

plt.savefig("results/gradcam_comparison.png")

plt.show()