🔍 FusionInspect AI
Intelligent Industrial Defect Detection System

An AI-powered industrial visual inspection system designed to identify product defects using multi-level feature extraction, feature fusion, and anomaly detection.

📌 About The Project

FusionInspect AI is an intelligent industrial defect detection system developed to automate the process of identifying defects in manufactured products through image analysis.

Traditional industrial quality inspection often relies on manual observation, which can be time-consuming and inconsistent. FusionInspect AI aims to make this process more efficient by combining multiple image-processing and feature-extraction techniques to analyze product images and detect anomalies.

The system follows a modular architecture that integrates RGB features, texture features, edge features, and deep learning-based features through a dedicated feature fusion engine.

The project supports multiple industrial product categories and provides a structured pipeline for image preprocessing, feature extraction, anomaly detection, and result visualization.

✨ Key Features
Multi-Feature Extraction: Extracts RGB, texture, edge, and deep features from input images.
Feature Fusion Engine: Combines different feature representations for comprehensive image analysis.
Anomaly Detection: Identifies potential defects and irregularities in industrial products.
Image Preprocessing: Processes input images before feature extraction and analysis.
Multiple Product Categories: Supports different industrial object categories.
Deep Feature Analysis: Incorporates deep feature extraction into the inspection pipeline.
Modular Architecture: Each major functionality is implemented in a separate Python module.
Graphical User Interface: Includes a GUI component for interacting with the application.
Model Training: Provides a dedicated script for training models.
🏗️ System Architecture

FusionInspect AI follows a modular architecture in which different feature extraction techniques contribute to the overall inspection process.

Workflow
text
             Input Product Image
                     |
                     v
             Image Preprocessing
                     |
          +----------+----------+
          |          |          |
          v          v          v
       RGB       Texture      Edge
     Features    Features   Features
          |          |          |
          +----------+----------+
                     |
                     v
               Deep Features
                     |
                     v
               Feature Fusion
                     |
                     v
              Anomaly Detection
                     |
                     v
              Inspection Output
                     |
                     v
             Defect Visualization

📸 Application Screenshots

This section showcases the actual application interface, inspection workflow, and defect detection results.

1. Main Application Interface
![Screenshot 1](Screenshot%202026-12-05%20133443.png)

2. Input Product Image
![Screenshot 2](Screenshot%202026-12-05%20133533.png)

3. Defect Detection Results
![Screenshot 3](Screenshot%202026-12-05%20133550.png)


!Defect Detection Results

📂 Dataset

The project includes a structured dataset directory containing multiple industrial product categories.

The currently organized categories include:

Category	Description
Capsule	Industrial capsule images
Grid	Grid surface images
Pill	Pharmaceutical pill images
Screw	Screw product images
Tile	Tile surface images
Toothbrush	Toothbrush product images
Transistor	Electronic component images
Utilities	Additional utility dataset
Wood	Wood surface images
Zipper	Zipper product images

The dataset is organized to support image-based inspection and anomaly detection experiments across different product types.

📁 Project Structure
text
FusionInspect-AI/
│
├── core/
│   ├── __init__.py
│   ├── anomaly_detector.py
│   ├── dataset_loader.py
│   ├── deep_features.py
│   ├── edge_features.py
│   ├── fusion_engine.py
│   ├── preprocessing.py
│   ├── rgb_features.py
│   └── texture_features.py
│
├── database/
│
├── dataset/
│   ├── capsule/
│   ├── grid/
│   ├── pill/
│   ├── screw/
│   ├── tile/
│   ├── toothbrush/
│   ├── transistor/
│   ├── utils/
│   ├── wood/
│   └── zipper/
│
├── gui/
│
├── models/
│
├── outputs/
│
├── app.py
├── main.py
├── train_models.py
│
├── test_dataset.py
├── test_deep.py
├── test_edges.py
├── test_environment.py
├── test_fusion.py
├── test_models.py
├── test_preprocessing.py
├── test_rgb.py
├── test_texture.py
│
├── sample.jpg
├── requirements.txt
├── license.txt
└── readme.txt

⚙️ Core Modules
Module	Functionality
preprocessing.py	Image preprocessing
rgb_features.py	RGB feature extraction
texture_features.py	Texture feature extraction
edge_features.py	Edge feature extraction
deep_features.py	Deep feature extraction
fusion_engine.py	Feature fusion
anomaly_detector.py	Anomaly detection
dataset_loader.py	Dataset loading and management
🧠 Model Training

The project includes a dedicated model training script:

bash
python train_models.py


The models/ directory is used to organize model-related files and artifacts.

🧪 Testing

Individual testing scripts are provided to evaluate different components of the system.

Test File	Component
test_environment.py	Environment validation
test_dataset.py	Dataset loading
test_preprocessing.py	Image preprocessing
test_rgb.py	RGB feature extraction
test_edges.py	Edge feature extraction
test_texture.py	Texture feature extraction
test_deep.py	Deep feature extraction
test_fusion.py	Feature fusion
test_models.py	Model testing
🛠️ Technologies Used
Python
Image Processing
Computer Vision
Feature Extraction
Deep Learning
Anomaly Detection
Graphical User Interface Development

Refer to requirements.txt for the complete list of project dependencies.

🔮 Future Enhancements
Improve defect detection performance.
Explore advanced feature fusion techniques.
Support additional industrial product categories.
Enhance defect localization and visualization.
Introduce detailed inspection reports.
Improve processing efficiency.
Expand GUI functionality.
Explore real-time industrial inspection capabilities.
📜 License

Please refer to the license.txt file included in this repository for licensing information.

👩‍💻 Author

Siddhi Chokshi

GitHub: @siddhichokshi1
Project Repository: FusionInspect AI

⭐ If you find this project interesting, consider giving the repository a star!

FusionInspect AI — Making Industrial Quality Inspection Smarter.



Attribution
-----------
If you use the dataset in scientific work, please cite:

Paul Bergmann, Michael Fauser, David Sattlegger, and Carsten Steger,
"A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection",
IEEE Conference on Computer Vision and Pattern Recognition, 2019


License
-------
Copyright 2019 MVTec Software GmbH

This work is licensed under a Creative Commons 
Attribution-NonCommercial-ShareAlike 4.0 International License.

You should have received a copy of the license along with this work.
If not, see <http://creativecommons.org/licenses/by-nc-sa/4.0/>.

For using the data in a way that falls under the commercial use clause
of the license, please contact us.


Contact
-------
If you have any questions or comments about the dataset, feel free to
contact us via: paul.bergmann@mvtec.com, fauser@mvtec.com,
sattlegger@mvtec.com, steger@mvtec.com
