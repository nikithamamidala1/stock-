# stock_prediction.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ----------------- Load Dataset -----------------
df = pd.read_csv("stock_prices.csv")

# Use "Open" price to predict "Close" price
X = df[["Open"]]   # Feature
y = df["Close"]    # Target

# ----------------- Train/Test Split -----------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ----------------- Train Model -----------------
model = LinearRegression()
model.fit(X_train, y_train)

# ----------------- Predictions -----------------
y_pred = model.predict(X_test)

# ----------------- Evaluation -----------------
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# ----------------- Future Prediction -----------------
future_open_prices = pd.DataFrame({"Open": [130, 135, 140, 145, 150]})
future_close_pred = model.predict(future_open_prices)

print("\n📊 Predicted Stock Closing Prices:")
for open_price, close_price in zip(future_open_prices["Open"], future_close_pred):
    print(f"Open {open_price} → Predicted Close {close_price:.2f}")
