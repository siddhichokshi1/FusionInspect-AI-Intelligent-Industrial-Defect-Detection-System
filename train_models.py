
import cv2
import numpy as np

from pathlib import Path
from tqdm import tqdm

from core.preprocessing import ImagePreprocessor
from core.rgb_features import RGBFeatureExtractor
from core.edge_features import EdgeFeatureExtractor
from core.texture_features import TextureFeatureExtractor
from core.deep_features import DeepFeatureExtractor
from core.fusion_engine import FeatureFusionEngine
from core.anomaly_detector import AnomalyDetector


# =====================================================
# CONFIGURATION
# =====================================================

DATASET_PATH = Path("dataset")

MODEL_PATH = Path("models")

CATEGORIES = [
    "capsule",
    "grid",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper"
]

# Initial integration test:
# Set to None later to use every available normal image.

MAX_TRAIN_IMAGES = 20

IMAGE_SIZE = (256, 256)


# =====================================================
# INITIALIZE FEATURE EXTRACTORS
# =====================================================

print("\nFUSIONINSPECT AI")
print("MODEL TRAINING PIPELINE")
print("=" * 60)

print("\nInitializing feature extraction modules...")

preprocessor = ImagePreprocessor(
    image_size=IMAGE_SIZE
)

rgb_extractor = RGBFeatureExtractor()

edge_extractor = EdgeFeatureExtractor()

texture_extractor = TextureFeatureExtractor()

print("Loading ResNet18...")

deep_extractor = DeepFeatureExtractor()

fusion_engine = FeatureFusionEngine()

print("All feature extractors initialized!")


# =====================================================
# FEATURE EXTRACTION
# =====================================================

def extract_fused_features(image_path):

    results = preprocessor.process_image(
        image_path
    )

    rgb_features = rgb_extractor.extract_features(
        results["rgb"]
    )

    edge_features = edge_extractor.extract_features(
        results["grayscale"]
    )

    texture_features = texture_extractor.extract_features(
        results["grayscale"]
    )

    deep_features = deep_extractor.extract_features(
        results["rgb"]
    )

    feature_groups = fusion_engine.extract_feature_groups(
        rgb_features,
        edge_features,
        texture_features,
        deep_features
    )

    fused_features = fusion_engine.fuse_features(
        feature_groups
    )

    return fused_features


# =====================================================
# CATEGORY TRAINING
# =====================================================

def train_category(category):

    print("\n" + "=" * 60)

    print(
        f"TRAINING CATEGORY: {category.upper()}"
    )

    print("=" * 60)

    train_path = (
        DATASET_PATH
        / category
        / "train"
        / "good"
    )

    if not train_path.exists():

        print(
            f"Training directory not found: {train_path}"
        )

        return False

    image_paths = sorted(
        list(train_path.glob("*.png"))
        + list(train_path.glob("*.jpg"))
        + list(train_path.glob("*.jpeg"))
    )

    if not image_paths:

        print(
            f"No training images found for {category}"
        )

        return False

    if MAX_TRAIN_IMAGES is not None:

        image_paths = image_paths[:MAX_TRAIN_IMAGES]

    print(
        f"Normal training images: {len(image_paths)}"
    )

    feature_vectors = []

    print("\nExtracting features...")

    for image_path in tqdm(
        image_paths,
        desc=category
    ):

        try:

            fused_features = extract_fused_features(
                image_path
            )

            feature_vectors.append(
                fused_features
            )

        except Exception as error:

            print(
                f"\nError processing {image_path}: {error}"
            )

    if len(feature_vectors) < 2:

        print(
            "Insufficient valid training images."
        )

        return False

    feature_matrix = np.asarray(
        feature_vectors,
        dtype=np.float32
    )

    print("\nFEATURE EXTRACTION RESULTS")

    print(
        "Feature matrix shape:",
        feature_matrix.shape
    )

    print(
        "All values finite:",
        np.all(np.isfinite(feature_matrix))
    )

    # =================================================
    # TRAIN ISOLATION FOREST
    # =================================================

    detector = AnomalyDetector(
        category=category,
        n_estimators=200,
        contamination="auto"
    )

    detector.train(
        feature_matrix
    )

    # =================================================
    # SAVE MODEL
    # =================================================

    MODEL_PATH.mkdir(
        parents=True,
        exist_ok=True
    )

    save_path = (
        MODEL_PATH
        / f"{category}_model.joblib"
    )

    detector.save_model(
        save_path
    )

    print(
        f"\n{category.upper()} MODEL TRAINED SUCCESSFULLY!"
    )

    return True


# =====================================================
# MAIN TRAINING PIPELINE
# =====================================================

def main():

    successful_categories = []

    failed_categories = []

    print("\nSTARTING CATEGORY-WISE TRAINING")

    print(
        f"Number of categories: {len(CATEGORIES)}"
    )

    print(
        f"Maximum images per category: "
        f"{MAX_TRAIN_IMAGES}"
    )

    for category in CATEGORIES:

        try:

            success = train_category(
                category
            )

            if success:

                successful_categories.append(
                    category
                )

            else:

                failed_categories.append(
                    category
                )

        except Exception as error:

            print(
                f"\nTraining failed for {category}: {error}"
            )

            failed_categories.append(
                category
            )

    # =================================================
    # TRAINING SUMMARY
    # =================================================

    print("\n" + "=" * 60)

    print("TRAINING SUMMARY")

    print("=" * 60)

    print(
        f"Successful categories: "
        f"{len(successful_categories)}"
    )

    for category in successful_categories:

        print(
            f"[SUCCESS] {category}"
        )

    print(
        f"\nFailed categories: "
        f"{len(failed_categories)}"
    )

    for category in failed_categories:

        print(
            f"[FAILED] {category}"
        )

    print("\nMODEL DIRECTORY:")

    print(
        MODEL_PATH.resolve()
    )

    print("\nTRAINING PIPELINE COMPLETED!")


# =====================================================
# EXECUTION
# =====================================================

if __name__ == "__main__":

    main()
