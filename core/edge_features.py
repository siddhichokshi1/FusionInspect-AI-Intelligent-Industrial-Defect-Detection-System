
import cv2
import numpy as np


class EdgeFeatureExtractor:

    def __init__(self):
        pass

    def canny_detection(self, image):

        if image is None:
            raise ValueError("Input image is empty")

        edges = cv2.Canny(
            image,
            threshold1=50,
            threshold2=150
        )

        return edges

    def sobel_detection(self, image):

        if image is None:
            raise ValueError("Input image is empty")

        grad_x = cv2.Sobel(
            image,
            cv2.CV_32F,
            1,
            0,
            ksize=3
        )

        grad_y = cv2.Sobel(
            image,
            cv2.CV_32F,
            0,
            1,
            ksize=3
        )

        magnitude = cv2.magnitude(
            grad_x,
            grad_y
        )

        magnitude = cv2.normalize(
            magnitude,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        return magnitude.astype(np.uint8)

    def extract_edge_statistics(self, edges):

        total_pixels = edges.size

        edge_pixels = np.count_nonzero(edges)

        edge_density = edge_pixels / total_pixels

        return {
            "edge_pixels": int(edge_pixels),
            "total_pixels": int(total_pixels),
            "edge_density": float(edge_density)
        }

    def extract_features(self, image):

        canny = self.canny_detection(image)

        sobel = self.sobel_detection(image)

        statistics = self.extract_edge_statistics(canny)

        return {
            "canny": canny,
            "sobel": sobel,
            "edge_density": statistics["edge_density"],
            "edge_pixels": statistics["edge_pixels"]
        }


if __name__ == "__main__":

    print("Edge Feature Extraction Module Ready")
