from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

# Load trained model
with open("MLR.pkl", "rb") as file:
    model = pickle.load(file)


# City mapping
city_map = {
    "Algona": 0,
    "Auburn": 1,
    "Beaux Arts Village": 2,
    "Bellevue": 3,
    "Black Diamond": 4,
    "Bothell": 5,
    "Burien": 6,
    "Carnation": 7,
    "Clyde Hill": 8,
    "Covington": 9,
    "Des Moines": 10,
    "Duvall": 11,
    "Enumclaw": 12,
    "Fall City": 13,
    "Federal Way": 14,
    "Inglewood-Finn Hill": 15,
    "Issaquah": 16,
    "Kenmore": 17,
    "Kent": 18,
    "Kirkland": 19,
    "Lake Forest Park": 20,
    "Maple Valley": 21,
    "Medina": 22,
    "Mercer Island": 23,
    "Milton": 24,
    "Newcastle": 25,
    "Normandy Park": 26,
    "North Bend": 27,
    "Pacific": 28,
    "Preston": 29,
    "Ravensdale": 30,
    "Redmond": 31,
    "Renton": 32,
    "Sammamish": 33,
    "SeaTac": 34,
    "Seattle": 35,
    "Shoreline": 36,
    "Skykomish": 37,
    "Snoqualmie": 38,
    "Snoqualmie Pass": 39,
    "Tukwila": 40,
    "Vashon": 41,
    "Woodinville": 42,
    "Yarrow Point": 43
}


# Country mapping
country_map = {
    "USA": 0
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:

        # Convert date
        date_value = pd.to_datetime(request.form["date"])

        day = date_value.day
        month = date_value.month
        year = date_value.year

        # Get city and convert it to a number
        city_name = request.form["city"]
        city = city_map[city_name]

        # Get country and convert it to a number
        country_name = request.form["country"]
        country = country_map[country_name]

        # Create input dictionary
        input_dict = {
            "day": day,
            "month": month,
            "year": year,
            "bedrooms": float(request.form["bedrooms"]),
            "bathrooms": float(request.form["bathrooms"]),
            "sqft_living": float(request.form["sqft_living"]),
            "sqft_lot": float(request.form["sqft_lot"]),
            "floors": float(request.form["floors"]),
            "waterfront": int(request.form["waterfront"]),
            "view": int(request.form["view"]),
            "condition": int(request.form["condition"]),
            "sqft_above": float(request.form["sqft_above"]),
            "sqft_basement": float(request.form["sqft_basement"]),
            "yr_built": int(request.form["yr_built"]),
            "yr_renovated": int(request.form["yr_renovated"]),
            "city": city,
            "country": country
        }

        # Convert to DataFrame
        input_data = pd.DataFrame([input_dict])

        # Put columns in the same order used during training
        if hasattr(model, "feature_names_in_"):
            input_data = input_data[list(model.feature_names_in_)]

        # Predict
        prediction = model.predict(input_data)[0]

        return render_template(
            "index.html",
            prediction_text=f"{prediction:,.2f}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            error=f"Prediction Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)