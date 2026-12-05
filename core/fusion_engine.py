
import numpy as np


class FeatureFusionEngine:

    def __init__(self):

        # Relative contribution of each feature group.
        self.weights = {
            "rgb": 0.20,
            "edge": 0.15,
            "texture": 0.25,
            "deep": 0.40
        }

        self.feature_dimensions = {}

    def _validate_array(self, values, name):

        array = np.asarray(
            values,
            dtype=np.float32
        ).flatten()

        if array.size == 0:
            raise ValueError(
                f"{name} features cannot be empty."
            )

        if not np.all(np.isfinite(array)):
            raise ValueError(
                f"{name} features contain invalid values."
            )

        return array

    def prepare_rgb_features(self, features):

        histogram = self._validate_array(
            features["histogram"],
            "RGB histogram"
        )

        mean = self._validate_array(
            features["mean"],
            "RGB mean"
        )

        std = self._validate_array(
            features["std"],
            "RGB standard deviation"
        )

        return np.concatenate([
            histogram,
            mean,
            std
        ])

    def prepare_edge_features(self, features):

        edge_density = float(
            features["edge_density"]
        )

        edge_pixels = float(
            features["edge_pixels"]
        )

        total_pixels = float(
            features["canny"].size
        )

        sobel = np.asarray(
            features["sobel"],
            dtype=np.float32
        )

        sobel_mean = float(np.mean(sobel))
        sobel_std = float(np.std(sobel))

        return np.array([
            edge_density,
            edge_pixels / max(total_pixels, 1),
            sobel_mean / 255.0,
            sobel_std / 255.0
        ], dtype=np.float32)

    def prepare_texture_features(self, features):

        lbp_histogram = self._validate_array(
            features["lbp_histogram"],
            "LBP histogram"
        )

        glcm = features["glcm"]

        glcm_values = np.array([
            glcm["contrast"],
            glcm["homogeneity"],
            glcm["energy"],
            glcm["correlation"]
        ], dtype=np.float32)

        return np.concatenate([
            lbp_histogram,
            glcm_values
        ])

    def prepare_deep_features(self, features):

        layer2 = np.asarray(
            features["layer2"],
            dtype=np.float32
        )

        layer3 = np.asarray(
            features["layer3"],
            dtype=np.float32
        )

        if layer2.ndim != 3 or layer3.ndim != 3:
            raise ValueError(
                "Deep features must have shape "
                "(channels, height, width)."
            )

        layer2_mean = np.mean(
            layer2,
            axis=(1, 2)
        )

        layer3_mean = np.mean(
            layer3,
            axis=(1, 2)
        )

        return np.concatenate([
            layer2_mean,
            layer3_mean
        ]).astype(np.float32)

    def extract_feature_groups(
        self,
        rgb_features,
        edge_features,
        texture_features,
        deep_features
    ):

        groups = {
            "rgb": self.prepare_rgb_features(
                rgb_features
            ),

            "edge": self.prepare_edge_features(
                edge_features
            ),

            "texture": self.prepare_texture_features(
                texture_features
            ),

            "deep": self.prepare_deep_features(
                deep_features
            )
        }

        for name, values in groups.items():

            self.feature_dimensions[name] = len(values)

        return groups

    def fuse_features(self, feature_groups):

        fused_parts = []

        expected_groups = [
            "rgb",
            "edge",
            "texture",
            "deep"
        ]

        for name in expected_groups:

            if name not in feature_groups:
                raise ValueError(
                    f"Missing feature group: {name}"
                )

            values = self._validate_array(
                feature_groups[name],
                name
            )

            # L2 normalization prevents feature groups
            # with larger numerical magnitudes from
            # dominating the fusion process.

            norm = np.linalg.norm(values)

            if norm > 1e-8:

                normalized = values / norm

            else:

                normalized = np.zeros_like(values)

            weighted = (
                normalized * self.weights[name]
            )

            fused_parts.append(weighted)

        fused_vector = np.concatenate(
            fused_parts
        ).astype(np.float32)

        if not np.all(np.isfinite(fused_vector)):
            raise ValueError(
                "Fusion produced invalid numerical values."
            )

        return fused_vector


if __name__ == "__main__":

    print("FusionInspect AI")
    print("Feature Fusion Engine")
    print("------------------------------")
    print("RGB feature preparation: Ready")
    print("Edge feature preparation: Ready")
    print("Texture feature preparation: Ready")
    print("Deep feature preparation: Ready")
    print("L2 normalization: Ready")
    print("Feature fusion: Ready")
