
import cv2
import numpy as np
from pathlib import Path


class ImagePreprocessor:

    def __init__(self, image_size=(256, 256)):
        self.image_size = image_size

    def load_image(self, image_path):

        image_path = str(image_path)

        image = cv2.imread(image_path)

        if image is None:
            raise ValueError(
                f"Could not load image: {image_path}"
            )

        return image

    def resize_image(self, image):

        resized = cv2.resize(
            image,
            self.image_size,
            interpolation=cv2.INTER_AREA
        )

        return resized

    def convert_to_rgb(self, image):

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )

    def convert_to_grayscale(self, image):

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    def remove_noise(self, image):

        denoised = cv2.GaussianBlur(
            image,
            (3, 3),
            0
        )

        return denoised

    def normalize_image(self, image):

        normalized = image.astype(
            np.float32
        ) / 255.0

        return normalized

    def process_image(self, image_path):

        original = self.load_image(image_path)

        resized = self.resize_image(original)

        rgb = self.convert_to_rgb(resized)

        grayscale = self.convert_to_grayscale(resized)

        denoised = self.remove_noise(grayscale)

        normalized = self.normalize_image(rgb)

        return {
            "original": original,
            "resized": resized,
            "rgb": rgb,
            "grayscale": grayscale,
            "denoised": denoised,
            "normalized": normalized
        }


if __name__ == "__main__":

    print("Image Preprocessing Module")
    print("Ready to process industrial images.")
