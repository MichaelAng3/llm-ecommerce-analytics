# Evaluating the Effectiveness of LLMs in Predictive Analytics for Consumer Behavior in E-commerce

This repository contains the code for a value driven approach to predicting product star ratings from Amazon reviews and understand which factors contribute to the satisfaction or not of the customers. Instead of text embeddings, we extract **psychologically grounded features** using **Holbrook’s Consumer Value Framework** (Efficiency, Excellence, Play, Aesthetics, Esteem, Status, Ethics, Spirituality) with **GPT-4.1 nano** and train transparent tabular models with **H2O AutoML**.

## Project Overview
- **Dataset**: [Amazon Reviews Multilingual US v1.00](https://www.kaggle.com/datasets/cynthiarempel/amazon-us-customer-reviews-dataset) (~7M entries). Due to its size, the original dataset haven't been uploaded.  
- **Sample**: Balanced subset of 100,000 reviews (20k per star rating).  
- **Feature extraction**: GPT-4.1 nano (few-shot prompting) → 8D value vectors:  
  `Efficiency, Excellence, Play, Aesthetics, Esteem, Status, Ethics, Spirituality`.  
- **Modeling**: H2O AutoML trains GBM, XGBoost, DRF, XRT, GLM, Deep Learning, Stacked Ensembles.  
- **Best model**: **XGBoost** with RMSE = 0.86, MAE = 0.68.  
- **Explainability**: Variable Importance, PDP, ICE, SHAP.


## 1. Project Goals

1. Extract **interpretable, theory-aligned** value features from reviews with an LLM.  
2. Build accurate, **explainable** rating predictors on tabular features.  
3. Provide **actionable insights** for product and CX teams (what *drives* ratings).


## 2. Pipeline Overview

1. **Data Preparation** (`Code/EDA.ipynb`)  
   Handles dataset filtering and cleaning. Keeps only relevant columns (`product_category`, `star_rating`, `helpful_votes`, `review_headline`, `review_body`), removes HTML tags and artefacts, normalises text and creates a balanced dataset with 20k reviews per star rating.

2. **LLM Feature Extraction** (`Code/LLM Feature Extraction.ipynb`)  
   Uses GPT-4.1 nano with few-shot prompting to extract Holbrook’s eight value dimensions from each review. Produces an 8-dimensional feature vector for every entry.

3. **LLM Validation** (`Code/LLM Validation.ipynb`)  
   The extracted 8-dimensional vectors were validated against a **human-annotated set of 100 reviews**. Both the model outputs and human annotations were converted into comparable lists. Validation checked whether each value dimension (Efficiency, Excellence, etc.) matched the human label. 

4. **Model Training** (`Code/Auto ML Framework.ipynb`)  
   Runs H2O AutoML to train multiple regression models (GBM, XGBoost, DRF/XRT, GLM, Deep Learning, and Stacked Ensembles). Selects the best model based on validation metrics (MAE, RMSE) and evaluates it on a test set. Generates interpretability plots, including variable importance rankings, partial dependence plots (PDP), individual conditional expectation (ICE) curves and SHAP values, to show how different value dimensions influence predictions.


## 3. Environment Setup

This project was developed and tested in **Google Colab** using Jupyter notebooks.  
No manual virtual environment setup is required.  

To install the required packages inside Colab, run:
```bash
!pip install -r requirements.txt
```

## 4. Requirements
See requirements.txt for full dependency list.