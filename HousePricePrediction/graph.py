import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("train.csv")

# Create scatter plot
plt.scatter(df["GrLivArea"], df["SalePrice"])

plt.xlabel("Living Area (sq ft)")
plt.ylabel("Sale Price")
plt.title("House Price vs Living Area")

plt.show()