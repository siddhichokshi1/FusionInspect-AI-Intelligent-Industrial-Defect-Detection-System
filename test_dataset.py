
from core.dataset_loader import MVTecDatasetLoader


print("\nFUSIONINSPECT AI")
print("DATASET LOADER TEST")
print("=" * 50)


# Step 1: Initialize dataset loader

loader = MVTecDatasetLoader("dataset")


# Step 2: Display categories

categories = loader.get_categories()

print("\nAVAILABLE CATEGORIES")
print("-" * 50)

for category in categories:
    print(category)


# Step 3: Display dataset summary

summary = loader.get_dataset_summary()

print("\nDATASET SUMMARY")
print("-" * 70)

print(
    f"{'CATEGORY':<15}"
    f"{'TRAIN':<12}"
    f"{'TEST':<12}"
    f"{'NORMAL':<12}"
    f"{'DEFECTIVE':<12}"
)

print("-" * 70)

for category, counts in summary.items():

    print(
        f"{category:<15}"
        f"{counts['train']:<12}"
        f"{counts['test']:<12}"
        f"{counts['normal_test']:<12}"
        f"{counts['defective_test']:<12}"
    )


# Step 4: Test capsule image paths

images = loader.get_image_paths(
    "capsule",
    "test"
)

print("\nCAPSULE TEST IMAGE DETAILS")
print("-" * 50)

print("Total images:", len(images))

if images:

    first_image = images[0]

    print("Image path:", first_image["path"])
    print("Category:", first_image["category"])
    print("Defect type:", first_image["defect_type"])
    print("Label:", first_image["label"])


# Step 5: Test ground truth lookup

defective_images = [
    image for image in images
    if image["label"] == 1
]

if defective_images:

    image = defective_images[0]

    mask = loader.get_ground_truth_path(
        image["category"],
        image["defect_type"],
        image["path"].name
    )

    print("\nGROUND TRUTH LOOKUP")
    print("-" * 50)

    print("Image:", image["path"].name)
    print("Defect:", image["defect_type"])
    print("Mask:", mask)


print("\nDATASET LOADER TEST COMPLETED!")
