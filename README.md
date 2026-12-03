# Classification of Road Surface Conditions for Automated Road Maintenance Monitoring

Data Mining project for the Data Analytics course.
A Convolutional Neural Network (CNN) that classifies road-surface images into six classes.

## Objectives
- Classify road-surface images into: **crack, pothole, damaged asphalt, water-filled pothole, open manhole, normal road surface**
- Build a model that automatically identifies road-surface conditions from images
- Evaluate the model on unseen test images

**Type:** Classification  |  **Algorithm:** CNN  |  **Tools:** Python, TensorFlow/Keras, OpenCV

## Dataset
Mendeley Data: https://data.mendeley.com/datasets/c43y93xswd/1
> The dataset is **not stored in this repository.** Download it from the link above (see [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md)).
> Check the license and citation details on the Mendeley page and cite the dataset in the paper.

## Pipeline

| Stage | What | Where | Status |
|---|---|---|---|
| 0 | Data understanding | `notebooks/01_data_cleaning.ipynb` | Ready |
| 1 | Cleaning (CV): corrupt files, duplicates, quality flags, split, resize 
| 2 | Algorithm: baseline CNN + transfer learning (MobileNetV2 / EfficientNetB0) |
| 3 | Training, testing, evaluation, Grad-CAM |
| 4 | Choose Final Model: EfficientNetb0 |
| 5 | Results system (Streamlit app, CNN image classifier) |
| 6 | System Testing |

Textbook mapping (Data Processing Chain / DW architecture):
data source -> transformation (cleaning) -> data mart (split folders) -> data mining (CNN) -> visualization (app).



## Team

| Member | Role | Branch prefix |
|---|---|---|
| _Name 1_ | Data cleaning (Stage 0-1) | `feature/data-*` |
| _Name 2_ | Models (Stage 2-3) | `feature/model-*` |
| _Name 3_ | App (Stage 4) | `feature/app-*` |
| _Name 4_ | Documentation / paper | `docs/*` |

## Results
Validation set (452 crops) unless noted. The test set (384 crops) was used once, for the final model only. Expect about ±3 points of uncertainty on validation accuracy and about ±5 on test.

| Model | Accuracy | Macro F1 | Notes |
|---|---|---|---|
| Baseline CNN (validation) | 0.325 | 0.339 | Underfitting. The normal class was almost never predicted. |
| MobileNetV2, fine-tuned (validation) | 0.575 | 0.598 | |
| EfficientNetB0, fine-tuned (validation) | 0.628 | 0.646 | Chosen model |
| **EfficientNetB0 (test)** | **0.609** | **0.652** | Final result. Open manhole: 9 of 11 found. |

An earlier split that did not keep copies of one photo together gave near-perfect scores. Those runs are invalid, and all numbers above come from the corrected split.

## Streamlit Setup Guide

Streamlit Project Setup Guide

Follow the steps below to set up and run the Streamlit application locally.

1. Clone the Repository (IF NAGAWA NA, NO NEED)

Open your terminal and clone the repository:

git clone [REPOSITORY_URL]

Then navigate into the project folder:

cd [PROJECT_FOLDER]
2. Install Streamlit

Install Streamlit using pip:

pip install streamlit

You can verify that Streamlit was installed successfully with:

streamlit --version

3. Set Up the Virtual Environment (.venv)

Create a virtual environment named .venv:

python -m venv .venv
Activate the Virtual Environment

Windows:

.venv\Scripts\activate

macOS / Linux:

source .venv/bin/activate

Once activated, your terminal should show something similar to:

(.venv)
Install Streamlit Inside .venv

After activating the virtual environment, install Streamlit:

pip install streamlit

Important: Make sure .venv is activated before installing packages or running the application.

4. Install the project requirements and add the model file

With .venv activated, from the project directory:

pip install -r requirements.txt

Use Python 3.10 to 3.13. TensorFlow does not officially support Python 3.14.

The trained model is not stored in Git. Put efficientnetb0_v2.keras in app/models/ (ask the team for the shared Drive link).
app/models/preprocessing_config.json is already in the repository.

5. Run the Streamlit Application

From the project directory, navigate to the app folder:

cd app

Run the Streamlit application:

streamlit run main.py

The complete command sequence will look like:

cd app
streamlit run main.py

Streamlit will provide a local URL in the terminal, usually:

http://localhost:8501

Open the URL in your browser to access the application.

Quick Setup

If you already have Python and Git installed, the basic setup is:

git clone [REPOSITORY_URL]
cd [PROJECT_FOLDER]

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt

cd app

streamlit run main.py or streamlit run app/main.py
Notes
Always activate .venv before running the application.
Use Python 3.10 to 3.13 (TensorFlow does not officially support 3.14).
Put efficientnetb0_v2.keras in app/models/ first. It is not stored in Git.
Replace [REPOSITORY_URL] and [PROJECT_FOLDER] with the actual repository information.
To leave the virtual environment, use:
deactivate