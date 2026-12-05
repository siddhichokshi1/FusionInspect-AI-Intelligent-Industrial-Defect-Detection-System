
import numpy as np
import csv

from pathlib import Path
from tqdm import tqdm

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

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

PROJECT_DIR = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_DIR / "dataset"
MODEL_DIR = PROJECT_DIR / "models"
OUTPUT_DIR = PROJECT_DIR / "outputs"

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

IMAGE_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".bmp"
}

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# =====================================================
# INITIALIZATION
# =====================================================

print("\nFUSIONINSPECT AI")
print("MODEL EVALUATION PIPELINE")
print("=" * 60)

print("\nInitializing feature extractors...")

processor = ImagePreprocessor()

rgb_extractor = RGBFeatureExtractor()

edge_extractor = EdgeFeatureExtractor()

texture_extractor = TextureFeatureExtractor()

deep_extractor = DeepFeatureExtractor()

fusion_engine = FeatureFusionEngine()

print("Feature extractors initialized successfully!")


# =====================================================
# FEATURE EXTRACTION
# =====================================================

def extract_features(image_path):

    results = processor.process_image(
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

    return fused_features.reshape(1, -1)


# =====================================================
# EVALUATE INDIVIDUAL CATEGORY
# =====================================================

def evaluate_category(category):

    print("\n" + "=" * 60)

    print(
        f"EVALUATING CATEGORY: {category.upper()}"
    )

    print("=" * 60)

    model_path = (
        MODEL_DIR / f"{category}_model.joblib"
    )

    if not model_path.exists():

        print(f"Model not found: {model_path}")

        return None

    # Load the custom AnomalyDetector object.
    # Do not use joblib.load() directly here.

    try:

        detector = AnomalyDetector.load_model(
            model_path
        )

    except Exception as error:

        print(f"Model loading failed: {error}")

        return None

    print("Model loaded successfully!")

    test_directory = (
        DATASET_DIR / category / "test"
    )

    if not test_directory.exists():

        print("Test directory not found!")

        return None

    y_true = []

    y_pred = []

    image_paths = []

    # Collect all test images

    for defect_folder in sorted(
        test_directory.iterdir()
    ):

        if not defect_folder.is_dir():
            continue

        label = (
            0 if defect_folder.name == "good" else 1
        )

        for image_path in sorted(
            defect_folder.iterdir()
        ):

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            image_paths.append(
                (image_path, label)
            )

    print(
        f"Total test images: {len(image_paths)}"
    )

    # Process test images

    successful_images = 0

    failed_images = 0

    for image_path, actual_label in tqdm(
        image_paths,
        desc=category
    ):

        try:

            features = extract_features(
                image_path
            )

            # Custom detector returns a dictionary.

            prediction_result = detector.predict(
                features
            )

            predicted_class = (
                prediction_result["predictions"][0]
            )

            predicted_label = (
                0 if predicted_class == "normal" else 1
            )

            y_true.append(actual_label)

            y_pred.append(predicted_label)

            successful_images += 1

        except Exception as error:

            failed_images += 1

            print(
                f"\nError processing {image_path}: {error}"
            )

    print("\nPROCESSING SUMMARY")

    print("-" * 40)

    print("Total images:", len(image_paths))

    print("Successfully processed:", successful_images)

    print("Failed images:", failed_images)

    if len(y_true) == 0:

        print("\nNo images evaluated!")

        return None

    # =================================================
    # CALCULATE EVALUATION METRICS
    # =================================================

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    # =================================================
    # DISPLAY RESULTS
    # =================================================

    print("\nEVALUATION RESULTS")

    print("-" * 50)

    print(f"Category: {category}")

    print(f"Images evaluated: {len(y_true)}")

    print(f"Accuracy:  {accuracy:.4f}")

    print(f"Precision: {precision:.4f}")

    print(f"Recall:    {recall:.4f}")

    print(f"F1 Score:  {f1:.4f}")

    print("\nCONFUSION MATRIX")

    print("Rows = Actual, Columns = Predicted")

    print("Class 0 = Normal")

    print("Class 1 = Defective")

    print(matrix)

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=[
                "Normal",
                "Defective"
            ],
            zero_division=0
        )
    )

    return {
        "category": category,
        "images": len(y_true),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }


# =====================================================
# MAIN EVALUATION PIPELINE
# =====================================================

def main():

    results = []

    print("\nSTARTING MODEL EVALUATION")

    for category in CATEGORIES:

        result = evaluate_category(
            category
        )

        if result is not None:

            results.append(result)

    if not results:

        print("\nNo models were evaluated!")

        return

    # =================================================
    # FINAL SUMMARY
    # =================================================

    print("\n" + "=" * 75)

    print("FINAL MODEL EVALUATION SUMMARY")

    print("=" * 75)

    print(
        f"{'CATEGORY':<15}"
        f"{'IMAGES':<10}"
        f"{'ACCURACY':<12}"
        f"{'PRECISION':<12}"
        f"{'RECALL':<12}"
        f"{'F1 SCORE':<12}"
    )

    print("-" * 75)

    for result in results:

        print(
            f"{result['category']:<15}"
            f"{result['images']:<10}"
            f"{result['accuracy']:<12.4f}"
            f"{result['precision']:<12.4f}"
            f"{result['recall']:<12.4f}"
            f"{result['f1_score']:<12.4f}"
        )

    # =================================================
    # OVERALL MACRO AVERAGES
    # =================================================

    macro_accuracy = np.mean([
        item["accuracy"] for item in results
    ])

    macro_precision = np.mean([
        item["precision"] for item in results
    ])

    macro_recall = np.mean([
        item["recall"] for item in results
    ])

    macro_f1 = np.mean([
        item["f1_score"] for item in results
    ])

    print("-" * 75)

    print("\nOVERALL MACRO AVERAGES")

    print(f"Accuracy:  {macro_accuracy:.4f}")

    print(f"Precision: {macro_precision:.4f}")

    print(f"Recall:    {macro_recall:.4f}")

    print(f"F1 Score:  {macro_f1:.4f}")

    # =================================================
    # SAVE EVALUATION REPORT
    # =================================================

    report_path = (
        OUTPUT_DIR / "evaluation_report.csv"
    )

    with open(
        report_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "category",
                "images",
                "accuracy",
                "precision",
                "recall",
                "f1_score"
            ]
        )

        writer.writeheader()

        writer.writerows(results)

    print(
        f"\nEvaluation report saved: {report_path}"
    )

    print("\nMODEL EVALUATION COMPLETED!")


# =====================================================
# EXECUTION
# =====================================================

if __name__ == "__main__":

    main()
