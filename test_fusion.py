
import numpy as np

from core.preprocessing import ImagePreprocessor
from core.rgb_features import RGBFeatureExtractor
from core.edge_features import EdgeFeatureExtractor
from core.texture_features import TextureFeatureExtractor
from core.deep_features import DeepFeatureExtractor
from core.fusion_engine import FeatureFusionEngine


print("\nFUSIONINSPECT AI")
print("FEATURE FUSION TEST")
print("=" * 45)


# STEP 1: Load and preprocess image

processor = ImagePreprocessor()

results = processor.process_image("sample.jpg")

rgb_image = results["rgb"]
grayscale = results["grayscale"]


# STEP 2: Extract RGB features

rgb_extractor = RGBFeatureExtractor()

rgb_features = rgb_extractor.extract_features(
    rgb_image
)


# STEP 3: Extract edge features

edge_extractor = EdgeFeatureExtractor()

edge_features = edge_extractor.extract_features(
    grayscale
)


# STEP 4: Extract texture features

texture_extractor = TextureFeatureExtractor()

texture_features = texture_extractor.extract_features(
    grayscale
)


# STEP 5: Extract deep features

deep_extractor = DeepFeatureExtractor()

deep_features = deep_extractor.extract_features(
    rgb_image
)


# STEP 6: Initialize fusion engine

fusion_engine = FeatureFusionEngine()


# STEP 7: Prepare feature groups

feature_groups = fusion_engine.extract_feature_groups(
    rgb_features,
    edge_features,
    texture_features,
    deep_features
)


print("\nINDIVIDUAL FEATURE DIMENSIONS")
print("-" * 45)

for name, values in feature_groups.items():

    print(f"{name.upper()}: {values.shape}")

    print(
        f"{name.upper()} norm: "
        f"{np.linalg.norm(values):.6f}"
    )


# STEP 8: Fuse features

fused_features = fusion_engine.fuse_features(
    feature_groups
)


# STEP 9: Display results

print("\nFEATURE FUSION RESULTS")
print("-" * 45)

print("Fused feature shape:", fused_features.shape)

print("Feature data type:", fused_features.dtype)

print(
    "All values finite:",
    np.all(np.isfinite(fused_features))
)

print("Minimum value:", np.min(fused_features))

print("Maximum value:", np.max(fused_features))

print(
    "Non-zero values:",
    np.count_nonzero(fused_features)
)

print(
    "Fusion vector norm:",
    np.linalg.norm(fused_features)
)


# STEP 10: Save fused features

np.save(
    "outputs/fused_features.npy",
    fused_features
)


print("\nFused features saved successfully!")

print("\nFEATURE FUSION TEST COMPLETED!")
