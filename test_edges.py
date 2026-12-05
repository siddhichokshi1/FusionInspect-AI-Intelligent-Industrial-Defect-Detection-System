
import cv2

from core.preprocessing import ImagePreprocessor
from core.edge_features import EdgeFeatureExtractor


# Load image
processor = ImagePreprocessor()

results = processor.process_image("sample.jpg")

grayscale = results["grayscale"]


# Initialize edge extractor
extractor = EdgeFeatureExtractor()


# Extract edge features
features = extractor.extract_features(grayscale)


print("\nEDGE FEATURE EXTRACTION RESULTS")
print("-" * 40)

print("Canny shape:", features["canny"].shape)

print("Sobel shape:", features["sobel"].shape)

print("Edge pixels:", features["edge_pixels"])

print("Edge density:", features["edge_density"])


# Save results
cv2.imwrite(
    "outputs/canny_edges.jpg",
    features["canny"]
)

cv2.imwrite(
    "outputs/sobel_edges.jpg",
    features["sobel"]
)

print("\nEdge images saved successfully!")

print("\nEDGE FEATURE EXTRACTION SUCCESSFUL!")
