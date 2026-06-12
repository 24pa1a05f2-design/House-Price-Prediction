import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("train.csv")

# Select features
X = df[["GrLivArea", "BedroomAbvGr", "FullBath"]]

# Target
y = df["SalePrice"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LinearRegression()

model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
score = r2_score(y_test, predictions)

print("R2 Score:", score)

# Sample prediction
house = [[2000, 3, 2]]

price = model.predict(house)

print("Predicted Price:", price[0])