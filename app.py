# app.py
from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load model
model = pickle.load(open('model/laptop_price_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        brand = int(request.form['brand'])  # Use encoded values
        speed = float(request.form['speed'])
        ram = int(request.form['ram'])
        storage = int(request.form['storage'])
        screen = float(request.form['screen'])
        weight = float(request.form['weight'])

        features = np.array([[brand, speed, ram, storage, screen, weight]])
        prediction = model.predict(features)[0]

        return render_template('index.html', prediction_text=f"💰 Predicted Price: ₹{int(prediction)}")
    except Exception as e:
        return render_template('index.html', prediction_text=f"⚠️ Error: {e}")

if __name__ == '__main__':
    app.run(debug=True)
