# Interpretable Breast Cancer Prediction

**Project:** Breast Cancer Classification Using Machine Learning

## 1. Project Overview

This project develops an interpretable machine-learning model to classify breast tumours as **benign or malignant** using measurements extracted from fine-needle aspirate (FNA) images.

The project follows the **CRISP-DM (Cross-Industry Standard Process for Data Mining)** methodology. It covers the complete data science workflow, from data preparation and exploration to model development, evaluation, interpretation, and deployment through an interactive dashboard.

The main objectives are to:

- Clean and assess the quality of the dataset.
- Explore the relationships and patterns within the breast cancer measurements.
- Compare seven machine-learning classification models.
- Evaluate model performance using nested cross-validation.
- Select a model that provides a balance between predictive performance and interpretability.
- Analyse prediction errors, classification thresholds, and model coefficients.
- Develop an interactive dashboard to demonstrate the final model.

The final selected model is **logistic regression**, chosen because it provides competitive classification performance while allowing its predictions to be interpreted.

## 2. Dataset

This project uses the **Wisconsin Diagnostic Breast Cancer (WDBC) dataset**, originally introduced by Street, Wolberg, and Mangasarian (1993).

The dataset contains 569 patient samples and 30 numerical features describing characteristics of cell nuclei extracted from fine-needle aspirate images.

For this project, 21 measurements are used as model inputs.

The target variable identifies each tumour as:
- **Benign (B)**
- **Malignant (M)**

The raw dataset is stored in `data/raw/` and is never modified. All cleaning and preprocessing are performed on working copies.

## 3. Project Structure

The repository is organised as follows:

```text
project/
│
├── data/
│   ├── raw/                  # Original, unchanged dataset
│   └── processed/            # Cleaned and processed data
│
├── src/
│   ├── 01_clean_eda.py       # Data cleaning and exploratory analysis
│   ├── 02_train_evaluate.py  # Model training and comparison
│   └── 03_final_model.py    # Final model and interpretation
│
├── dashboard/
│   ├── template.html         # Dashboard HTML template
│   ├── dashboard.html        # Generated interactive dashboard
│   └── dashboard_data.json  # Data used by the dashboard
│
├── 
│                
│   ├── models/               # Saved trained models
│   └── reports/              # Evaluation and analysis results
    └── models/ 
│
├── requirements.txt          # Required Python packages
└── README.md                 # Project documentation
```

*Note: The exact output folders depend on the paths defined in the Python scripts.*

## 4. Installation and Setup

### Step 1: Clone or download the repository

Download the repository and open its main project folder in Visual Studio Code.

### Step 2: Open the terminal

In VS Code, select **Terminal → New Terminal**.

Make sure the terminal is located in the project root directory (the folder containing `README.md` and `requirements.txt`).

### Step 3: Create a virtual environment (recommended)

For Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Step 4: Install the required packages

```bash
pip install -r requirements.txt
```

This installs the Python libraries required to clean the data, perform exploratory analysis, train and evaluate the models, and generate the dashboard data.

## 5. Running the Project

**Important:** Run the three Python scripts in the order shown below. Each stage prepares the outputs required by the following stage.

### Stage 1 – Data Cleaning and Exploratory Data Analysis

```bash
python src/01_clean_eda.py
```

This script:
- Loads the original dataset.
- Checks data quality, missing values, duplicates, and inconsistencies.
- Performs the required data cleaning.
- Records data quality decisions in a quality log.
- Explores the dataset using descriptive statistics and visualisations.
- Saves the cleaned data and EDA figures for later stages.

### Stage 2 – Model Training and Evaluation

```bash
python src/02_train_evaluate.py
```

This script:
- Loads the prepared dataset.
- Trains and compares seven candidate classification models.
- Uses nested cross-validation to evaluate model performance.
- Compares models using relevant classification metrics.
- Identifies the most suitable model based on predictive performance and project requirements.

**Note:** This stage may take several minutes because nested cross-validation involves repeatedly training and evaluating models.

### Stage 3 – Final Model, Interpretation, and Error Analysis

```bash
python src/03_final_model.py
```

This script:
- Trains and evaluates the selected logistic regression model.
- Evaluates performance on the held-out test set.
- Analyses classification errors, including false positives and false negatives.
- Examines the effect of different classification thresholds.
- Interprets model coefficients and feature contributions.
- Generates the data required by the interactive dashboard.

### Stage 4 – Launch the Dashboard

After successfully running the three Python scripts, open:

```text
dashboard/dashboard.html
```

The dashboard is generated using the HTML template and the data produced by the final-model script.

To view it in a browser, open the project in VS Code, install the **Live Server** extension, right-click `dashboard/dashboard.html`, and select **Open with Live Server**.

The dashboard allows users to:
- Explore the 114 held-out patients and their predicted probabilities.
- Adjust the classification threshold and observe changes in recall, precision, and F1-score.
- Examine the confusion matrix.
- Understand which measurements influence the model's predictions.
- Compare the selected model with other candidate models.
- Modify individual measurements using interactive sliders and observe changes in predicted probability.

## 6. Reproducibility

To make the results reproducible, a random seed of **42** is used throughout the project wherever applicable.

The original dataset in `data/raw/` remains unchanged. All processing, model training, and generated outputs are performed separately.

## 7. Important Notes and Limitations

This project is an academic research prototype developed for a university case study.

Although the dashboard demonstrates the model's predictions and interpretation, it is not a clinically validated diagnostic system.

The model has been evaluated using the available dataset and a held-out test set. Its performance on different hospitals, populations, or real-world clinical data has not been established.

**The dashboard must not be used to diagnose patients or replace professional medical assessment and pathological examination.**

