
import cv2
import numpy as np


class RGBFeatureExtractor:

    def __init__(self, bins=32):
        self.bins = bins

    def extract_color_histogram(self, image):

        if image is None:
            raise ValueError("Input image is empty")

        histograms = []

        for channel in range(3):

            histogram = cv2.calcHist(
                [image],
                [channel],
                None,
                [self.bins],
                [0, 256]
            )

            histogram = cv2.normalize(
                histogram,
                histogram
            )

            histograms.append(histogram.flatten())

        return np.concatenate(histograms)

    def extract_color_statistics(self, image):

        mean = np.mean(
            image,
            axis=(0, 1)
        )

        std = np.std(
            image,
            axis=(0, 1)
        )

        return {
            "mean": mean,
            "std": std
        }

    def extract_features(self, image):

        histogram = self.extract_color_histogram(image)

        statistics = self.extract_color_statistics(image)

        return {
            "histogram": histogram,
            "mean": statistics["mean"],
            "std": statistics["std"]
        }


if __name__ == "__main__":

    print("RGB Feature Extraction Module Ready")
