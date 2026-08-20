# ML_Mini_Project1
# 🏠 House Price Prediction

This project is a **Machine Learning-based House Price Prediction web application** developed using **Python, Scikit-learn, Pandas, and Flask**. The application predicts house prices based on features such as location, date, number of bedrooms and bathrooms, living area, lot area, floors, waterfront, view, condition, construction year, renovation year, city, and country.

The project uses a **Linear Regression model** for training and prediction. During data preprocessing, the date is separated into day, month, and year, while categorical values such as city and country are converted into numerical values for machine learning. The dataset is split into training and testing data, and the trained model is saved as `MLR.pkl`.
The Flask application provides a web interface where users can enter house details and receive a predicted price. The application converts user inputs into the required format, maintains the same feature order used during model training, and displays the prediction or an error message if necessary.

## ✨ Features

* Predict house prices using Machine Learning
* Linear Regression model
* Data preprocessing and feature engineering
* Date conversion into day, month, and year
* City and country mapping
* Automatic feature-order matching with the trained model
* User-friendly Flask web application
* Error handling for prediction requests
* Trained model saved using Pickle

## 🛠️ Technologies Used

* Python
* Flask
* Pandas
* NumPy
* Scikit-learn
* Pickle
* HTML/CSS

## 📂 Project Files

* `data.csv` – Dataset used for training the model
* `House_price_prediction.py` – Data preprocessing, model training, testing, and model saving
* `MLR.pkl` – Saved trained Linear Regression model
* `app.py` – Flask application for house price prediction
* `main.py` – Basic project entry script
* `Procfile` – Deployment configuration

## 🎯 Project Objective

The main objective of this project is to build a machine learning model that can estimate the price of a house based on its physical features and location, and make the model accessible through a simple web application.
 
