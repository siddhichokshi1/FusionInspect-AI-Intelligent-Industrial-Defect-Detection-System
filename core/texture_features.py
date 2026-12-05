
import cv2
import numpy as np

from skimage.feature import (
    local_binary_pattern,
    graycomatrix,
    graycoprops
)


class TextureFeatureExtractor:

    def __init__(self, radius=1, points=8):

        self.radius = radius
        self.points = points

    def extract_lbp(self, image):

        if image is None:
            raise ValueError("Input image is empty")

        lbp = local_binary_pattern(
            image,
            self.points,
            self.radius,
            method="uniform"
        )

        return lbp

    def extract_lbp_histogram(self, lbp):

        bins = self.points + 2

        histogram, _ = np.histogram(
            lbp.ravel(),
            bins=bins,
            range=(0, bins),
            density=True
        )

        return histogram

    def extract_glcm(self, image):

        if image is None:
            raise ValueError("Input image is empty")

        # Reduce grayscale levels for efficient computation
        quantized = (image // 16).astype(np.uint8)

        glcm = graycomatrix(
            quantized,
            distances=[1],
            angles=[0, np.pi / 4, np.pi / 2],
            levels=16,
            symmetric=True,
            normed=True
        )

        properties = {}

        for property_name in [
            "contrast",
            "homogeneity",
            "energy",
            "correlation"
        ]:

            values = graycoprops(
                glcm,
                property_name
            )

            properties[property_name] = float(
                np.mean(values)
            )

        return properties

    def extract_features(self, image):

        lbp = self.extract_lbp(image)

        lbp_histogram = self.extract_lbp_histogram(lbp)

        glcm_features = self.extract_glcm(image)

        return {
            "lbp": lbp,
            "lbp_histogram": lbp_histogram,
            "glcm": glcm_features
        }


if __name__ == "__main__":

    print("Texture Feature Extraction Module Ready")
