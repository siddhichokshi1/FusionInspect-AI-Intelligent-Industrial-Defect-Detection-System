
from pathlib import Path


class MVTecDatasetLoader:

    def __init__(self, dataset_dir="dataset"):

        self.dataset_dir = Path(dataset_dir)

        if not self.dataset_dir.exists():
            raise FileNotFoundError(
                f"Dataset directory not found: {self.dataset_dir}"
            )

        self.categories = sorted([
            folder.name
            for folder in self.dataset_dir.iterdir()
            if folder.is_dir()
            and folder.name != "utils"
            and (folder / "train").exists()
            and (folder / "test").exists()
        ])

    def get_categories(self):

        return self.categories

    def get_image_paths(self, category, split="train"):

        if category not in self.categories:
            raise ValueError(
                f"Unknown category: {category}"
            )

        if split not in ["train", "test"]:
            raise ValueError(
                "Split must be 'train' or 'test'."
            )

        split_dir = self.dataset_dir / category / split

        image_extensions = {
            ".png", ".jpg", ".jpeg", ".bmp"
        }

        images = []

        if not split_dir.exists():
            return images

        for defect_folder in sorted(split_dir.iterdir()):

            if not defect_folder.is_dir():
                continue

            label = (
                0 if defect_folder.name == "good" else 1
            )

            for image_path in sorted(defect_folder.iterdir()):

                if image_path.suffix.lower() in image_extensions:

                    images.append({
                        "path": image_path,
                        "category": category,
                        "defect_type": defect_folder.name,
                        "label": label
                    })

        return images

    def get_ground_truth_path(
        self,
        category,
        defect_type,
        image_name
    ):

        if defect_type == "good":
            return None

        mask_path = (
            self.dataset_dir
            / category
            / "ground_truth"
            / defect_type
            / f"{Path(image_name).stem}_mask.png"
        )

        if mask_path.exists():
            return mask_path

        return None

    def get_dataset_summary(self):

        summary = {}

        for category in self.categories:

            train_images = self.get_image_paths(
                category, "train"
            )

            test_images = self.get_image_paths(
                category, "test"
            )

            summary[category] = {
                "train": len(train_images),
                "test": len(test_images),
                "normal_test": sum(
                    item["label"] == 0
                    for item in test_images
                ),
                "defective_test": sum(
                    item["label"] == 1
                    for item in test_images
                )
            }

        return summary
