import torch.nn as nn
from torchvision import models

def get_model(name, num_classes):

    if name == "ResNet50":

        model = models.resnet50(weights="IMAGENET1K_V1")
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif name == "VGG16":

        model = models.vgg16(weights="IMAGENET1K_V1")
        model.classifier[6] = nn.Linear(4096, num_classes)

    elif name == "EfficientNetB0":

        model = models.efficientnet_b0(weights="IMAGENET1K_V1")
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif name == "VisionTransformer":

        model = models.vit_b_16(weights="IMAGENET1K_V1")
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)

    else:
        raise ValueError("Unknown model name")

    return model