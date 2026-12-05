
import cv2

from core.preprocessing import ImagePreprocessor
from core.texture_features import TextureFeatureExtractor


# Load and preprocess image
processor = ImagePreprocessor()

results = processor.process_image("sample.jpg")

grayscale = results["grayscale"]


# Initialize texture extractor
extractor = TextureFeatureExtractor()


# Extract texture features
features = extractor.extract_features(grayscale)


print("\nTEXTURE FEATURE EXTRACTION RESULTS")
print("-" * 45)

print("LBP shape:", features["lbp"].shape)

print(
    "LBP histogram shape:",
    features["lbp_histogram"].shape
)

print("\nGLCM FEATURES")

for name, value in features["glcm"].items():

    print(f"{name}: {value:.6f}")


# Save LBP visualization
lbp_visualization = cv2.normalize(
    features["lbp"],
    None,
    0,
    255,
    cv2.NORM_MINMAX
).astype("uint8")

cv2.imwrite(
    "outputs/lbp_texture.jpg",
    lbp_visualization
)


print("\nLBP visualization saved!")

print("\nTEXTURE FEATURE EXTRACTION SUCCESSFUL!")
