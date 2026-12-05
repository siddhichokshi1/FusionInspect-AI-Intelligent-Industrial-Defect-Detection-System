
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from torchvision.models import resnet18, ResNet18_Weights


class DeepFeatureExtractor:

    def __init__(self, device=None):

        # Select processing device
        if device is None:
            device = (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )

        self.device = torch.device(device)

        # Load pretrained ResNet18
        weights = ResNet18_Weights.DEFAULT

        self.model = resnet18(weights=weights)

        self.model = self.model.to(self.device)

        self.model.eval()

        # ImageNet normalization parameters
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406],
            dtype=torch.float32
        ).view(1, 3, 1, 1).to(self.device)

        self.std = torch.tensor(
            [0.229, 0.224, 0.225],
            dtype=torch.float32
        ).view(1, 3, 1, 1).to(self.device)

    def preprocess_image(self, image):

        if image is None:
            raise ValueError("Input image is empty")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(
                "Expected a three-channel RGB image"
            )

        # Convert image to float32
        image = image.astype(np.float32)

        # Convert 0-255 range to 0-1 if necessary
        if image.max() > 1.0:
            image = image / 255.0

        # Convert NumPy array to PyTorch tensor
        tensor = torch.from_numpy(image)

        # HWC to CHW
        tensor = tensor.permute(2, 0, 1)

        # Add batch dimension
        tensor = tensor.unsqueeze(0)

        tensor = tensor.to(self.device)

        # ImageNet normalization
        tensor = (tensor - self.mean) / self.std

        return tensor

    def extract_features(self, image):

        tensor = self.preprocess_image(image)

        with torch.no_grad():

            # Initial ResNet layers
            x = self.model.conv1(tensor)
            x = self.model.bn1(x)
            x = self.model.relu(x)
            x = self.model.maxpool(x)

            x = self.model.layer1(x)

            # Intermediate deep features
            features_layer2 = self.model.layer2(x)

            features_layer3 = self.model.layer3(
                features_layer2
            )

            # Upsample layer3 to layer2 spatial dimensions
            features_layer3 = F.interpolate(
                features_layer3,
                size=features_layer2.shape[2:],
                mode="bilinear",
                align_corners=False
            )

            # Combine deep feature representations
            fused_deep_features = torch.cat(
                [
                    features_layer2,
                    features_layer3
                ],
                dim=1
            )

            # Convert to NumPy
            fused_deep_features = (
                fused_deep_features
                .squeeze(0)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

        return {
            "layer2": features_layer2.squeeze(0).cpu().numpy(),
            "layer3": features_layer3.squeeze(0).cpu().numpy(),
            "deep_features": fused_deep_features
        }


if __name__ == "__main__":

    print("Deep Feature Extraction Module")
    print("ResNet18 architecture initialized.")
