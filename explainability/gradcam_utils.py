import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms

IMG_SIZE = 224


# ---------------------------------------
# IMAGE PREPROCESS (FIXED ✅)
# ---------------------------------------
def preprocess_image(image_path, device):
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    return tensor


# ---------------------------------------
# TARGET LAYER
# ---------------------------------------
def get_target_layer(model, model_name="resnet50"):

    if "resnet" in model_name.lower():
        return model.layer4[-1]

    elif "vgg" in model_name.lower():
        return model.features[-1]

    elif "efficientnet" in model_name.lower():
        return model.features[-1]

    else:
        raise ValueError("Unsupported model for GradCAM")


# ---------------------------------------
# GRADCAM CORE (FIXED ✅)
# ---------------------------------------
def generate_gradcam_for_model(model, image_path, model_name="resnet50"):

    device = next(model.parameters()).device
    input_tensor = preprocess_image(image_path, device)

    target_layer = get_target_layer(model, model_name)

    gradients = []
    activations = []

    def forward_hook(module, input, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    handle_f = target_layer.register_forward_hook(forward_hook)
    handle_b = target_layer.register_full_backward_hook(backward_hook)

    # Forward
    output = model(input_tensor)
    pred_class = output.argmax()

    # Backward
    model.zero_grad()
    output[0, pred_class].backward()

    grad = gradients[0]
    act = activations[0]

    # FIXED weight calculation
    weights = torch.mean(grad, dim=(2, 3), keepdim=True)

    cam = (weights * act).sum(dim=1).squeeze()

    cam = torch.relu(cam).detach().cpu().numpy()

    if cam.max() != 0:
        cam = cam / cam.max()

    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))

    handle_f.remove()
    handle_b.remove()

    return cam


# ---------------------------------------
# SAVE GRADCAM (ENHANCED VISUAL ✅)
# ---------------------------------------
def generate_gradcam(model, image_path, save_path, model_name="resnet50"):

    cam = generate_gradcam_for_model(model, image_path, model_name)

    img_np = cv2.imread(image_path)
    img_np = cv2.resize(img_np, (IMG_SIZE, IMG_SIZE))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)

    # FIXED overlay balance
    overlay = cv2.addWeighted(img_np, 0.5, heatmap, 0.5, 0)

    cv2.imwrite(save_path, overlay)


# ---------------------------------------
# MULTI-MODEL COMPARISON (UNCHANGED)
# ---------------------------------------
def compare_gradcams(models_dict, image_path, save_path="results/gradcam_comparison.png"):

    import matplotlib.pyplot as plt

    plt.figure(figsize=(12, 4))

    for i, (name, model) in enumerate(models_dict.items()):

        cam = generate_gradcam_for_model(model, image_path, name)

        img_np = cv2.imread(image_path)
        img_np = cv2.resize(img_np, (IMG_SIZE, IMG_SIZE))

        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(img_np, 0.5, heatmap, 0.5, 0)

        plt.subplot(1, len(models_dict), i + 1)
        plt.imshow(overlay[:, :, ::-1])
        plt.title(name)
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()