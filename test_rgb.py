
import cv2

from core.rgb_features import RGBFeatureExtractor
from core.preprocessing import ImagePreprocessor


# Load and preprocess image
processor = ImagePreprocessor()

results = processor.process_image("sample.jpg")

rgb_image = results["rgb"]


# Initialize RGB feature extractor
extractor = RGBFeatureExtractor(bins=32)


# Extract features
features = extractor.extract_features(rgb_image)


print("\nRGB FEATURE EXTRACTION RESULTS")
print("-" * 40)

print("Histogram shape:", features["histogram"].shape)

print("Mean RGB values:", features["mean"])

print("Standard deviation:", features["std"])

print("\nRGB FEATURE EXTRACTION SUCCESSFUL!")
