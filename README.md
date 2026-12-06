# Superstore Product Category Classification

A machine learning classification project built on the **Sample Superstore** dataset to predict product categories from order and sales details, complete with a trained model (`best_superstore_model.pkl`) and an interactive Streamlit web application (`app.py`).

## Project Structure
- `Superstore_Classification/Superstore_Classification.ipynb` – Data exploration, preprocessing, model training, and evaluation
- `Superstore_Classification/best_superstore_model.pkl` – Saved best-performing classification model
- `Superstore_Classification/Sample - Superstore.csv` – Superstore dataset used for training and testing
- `Superstore_Classification/app.py` – Interactive Streamlit web application for predictions
- `Superstore_Classification/Screenshots/` – Demo screenshots of the running application

## App Demo
![App Demo 1](Superstore_Classification/Screenshots/demo1.png)
![App Demo 2](Superstore_Classification/Screenshots/demo2.png)

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install pandas scikit-learn streamlit joblib
