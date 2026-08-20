import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
import pickle
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import sys


class HOUSE:
    def __init__(self, path):
        try:
            self.df = pd.read_csv(path)
            self.df['date'] = pd.to_datetime(self.df['date'])
            self.df['day'] = self.df['date'].dt.day
            self.df['month'] = self.df['date'].dt.month
            self.df['year'] = self.df['date'].dt.year
            self.df = self.df.drop('date', axis=1)
            for col in self.df.select_dtypes(include='object').columns:
                self.df[col] = self.df[col].astype('category').cat.codes
            self.x = self.df.iloc[:, 1:]
            self.y = self.df.iloc[:, 0]
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(self.x, self.y, test_size=0.2,
                                                                                    random_state=42)


        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")

    def train_data(self):
        try:
            print("training data")
            self.reg = LinearRegression()
            self.reg.fit(self.X_train, self.y_train)
            a = self.reg.coef_
            b = self.reg.intercept_
            print(f"m_value:{a}")
            print(f"m_value:{b}")
            train_pred = self.reg.predict(self.X_train)
            self.y_mean = self.y_train.mean()
            numerator = ((self.y_train - train_pred) ** 2).sum()
            denominator = ((self.y_train - self.y_mean) ** 2).sum()
            r2 = 1 - (numerator / denominator)
            print(f"r2_score:{r2}")
            mse = ((self.y_train - train_pred) ** 2).sum() / len(self.y_train)
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")

    def test_data(self):
        try:
            print("testing data")
            test_pred = self.reg.predict(self.X_test)
            y_test_mean = self.y_test.mean()
            numerator = ((self.y_test - test_pred) ** 2).sum()
            denominator = ((self.y_test - y_test_mean) ** 2).sum()
            r2 = 1 - (numerator / denominator)
            print(f"r2_score:{r2}")
            mse = ((self.y_test - test_pred) ** 2).sum() / len(self.y_test)
            print(f"mse:{mse}")
        except Exception as e:
            er_ty, er_msg, er_line = sys.exc_info()
            print(f"Error in line no : {er_line.tb_lineno} : due to : {er_msg} : reason : {er_ty}")
        with open("MLR.pkl", "wb") as f:
            pickle.dump(self.reg, f)


if __name__ == "__main__":
    obj = HOUSE("data.csv")
    obj.train_data()
    obj.test_data()
