# train_model.py
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
import os

# Load dataset
df = pd.read_csv("Laptop_price.csv")

# Encode Brand (categorical) to numbers
df['Brand'] = LabelEncoder().fit_transform(df['Brand'])

# Features and target
X = df[['Brand', 'Processor_Speed', 'RAM_Size', 'Storage_Capacity', 'Screen_Size', 'Weight']]
y = df['Price']

# Split & train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

# Save model
os.makedirs('model', exist_ok=True)
with open('model/laptop_price_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model trained and saved!")
