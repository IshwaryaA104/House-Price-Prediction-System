# Week 4 — House Price Prediction System

## Project Overview
An end-to-end machine-learning learning project that estimates a house price from property details. It uses Pandas for data handling, Scikit-learn Linear Regression for prediction, Joblib to save/load the trained model, and Streamlit for a simple user interface.

## Features
- Load and clean housing data.
- Explore property features and target price.
- Preprocess numerical and categorical features.
- Train/test split and Linear Regression model.
- Evaluate using MAE, RMSE, and R-squared.
- Save and load the trained model.
- Predict an estimated price through a Streamlit UI.

## Tools
Python, Pandas, NumPy, Scikit-learn, Streamlit, Joblib, VS Code or Google Colab.

## Project Structure
```text
House-Price-Prediction-System/
├── app.py
├── train_model.py
├── README.md
├── requirements.txt
├── data/
│   └── house_prices_sample.csv
├── outputs/
│   └── (trained model generated after training)
└── screenshots/
    └── (add terminal and Streamlit screenshots here)
```

## Setup
1. Extract or clone this repository.
2. Open the folder in VS Code.
3. Install the libraries:

```bash
pip install -r requirements.txt
```

## Train and Evaluate the Model
Run:

```bash
python train_model.py
```

The script prints the train/test sizes and evaluation metrics, then saves the trained pipeline to `outputs/house_price_model.joblib`.

## Launch the Streamlit App
After training the model, run:

```bash
streamlit run app.py
```

Open the local address shown in the terminal. Enter the area, bedrooms, bathrooms, property age, and location, then select **Predict House Price**.

## Dataset Note
The included `house_prices_sample.csv` is a **synthetic dataset created for this educational project**. It is not a real property-market dataset and should not be used to make actual buying, selling, or investment decisions. For realistic results, replace it with a reliable, appropriately licensed housing dataset.

## Model Evaluation
The training script reports:
- **MAE:** average absolute prediction error.
- **RMSE:** error metric that gives larger errors more weight.
- **R-squared:** how well the model explains variation in the test data.

## Author
Add your name here before publishing.
