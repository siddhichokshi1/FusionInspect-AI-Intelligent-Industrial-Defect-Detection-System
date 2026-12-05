
import cv2
from core.preprocessing import ImagePreprocessor

# Create a sample industrial-looking test image
sample = cv2.imread("sample.jpg")

if sample is None:

    print("sample.jpg not found!")
    print("Place an image named sample.jpg in the project folder.")

else:

    processor = ImagePreprocessor(
        image_size=(256, 256)
    )

    results = processor.process_image("sample.jpg")

    print("\nPREPROCESSING RESULTS")
    print("-" * 35)

    for name, image in results.items():

        print(
            f"{name}: Shape = {image.shape}"
        )

    # Save processed images
    cv2.imwrite(
        "outputs/grayscale.jpg",
        results["grayscale"]
    )

    cv2.imwrite(
        "outputs/denoised.jpg",
        results["denoised"]
    )

    print("\nImages saved in outputs folder!")
