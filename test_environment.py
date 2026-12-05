
import cv2
import numpy as np
import torch
import torchvision
import PySide6
import sklearn
import skimage
import matplotlib

print("\n" + "=" * 45)
print("       FUSIONINSPECT AI")
print("       ENVIRONMENT CHECK")
print("=" * 45)

print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("PySide6: Installed")
print("Scikit-learn:", sklearn.__version__)
print("Scikit-image:", skimage.__version__)
print("Matplotlib:", matplotlib.__version__)

print("\nCUDA available:", torch.cuda.is_available())
print("Device: CPU")

print("\nALL LIBRARIES LOADED SUCCESSFULLY!")
print("=" * 45)
