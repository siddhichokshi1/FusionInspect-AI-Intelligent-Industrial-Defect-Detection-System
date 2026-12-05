
from core.preprocessing import ImagePreprocessor
from core.deep_features import DeepFeatureExtractor


# Load and preprocess image
processor = ImagePreprocessor()

results = processor.process_image("sample.jpg")

rgb_image = results["rgb"]


# Initialize ResNet18 feature extractor
extractor = DeepFeatureExtractor()


print("\nRESNET18 DEEP FEATURE EXTRACTION")
print("-" * 45)

print("Processing device:", extractor.device)


# Extract deep features
features = extractor.extract_features(rgb_image)


print("\nFEATURE EXTRACTION RESULTS")

print(
    "Layer 2 shape:",
    features["layer2"].shape
)

print(
    "Layer 3 shape:",
    features["layer3"].shape
)

print(
    "Combined feature shape:",
    features["deep_features"].shape
)

print(
    "Feature data type:",
    features["deep_features"].dtype
)


print("\nDEEP FEATURE EXTRACTION SUCCESSFUL!")
