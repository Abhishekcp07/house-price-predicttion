
# STEP 1: Import required libraries
import pandas as pd              # For data handling
import numpy as np               # For numerical operations
import matplotlib.pyplot as plt  # For visualization

from sklearn.model_selection import train_test_split  # To split dataset
from sklearn.linear_model import LinearRegression     # Linear Regression model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib                    # To save the trained model


# STEP 2: Load the dataset
df = pd.read_csv("Housing.csv")

# Display first 5 rows
print("Dataset Preview:")
print(df.head())


# STEP 3: Basic dataset information
print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())


# STEP 4: Data Preprocessing
# Convert categorical Yes/No columns into numeric (1/0)

binary_columns = [
    'mainroad', 'guestroom', 'basement',
    'hotwaterheating', 'airconditioning', 'prefarea'
]

for col in binary_columns:
    df[col] = df[col].map({'yes': 1, 'no': 0})


# STEP 5: Handle categorical column using One-Hot Encoding
# Furnishing status has more than two categories
df = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True)


# STEP 6: Define Features (X) and Target (y)
X = df.drop('price', axis=1)  # Independent variables
y = df['price']               # Dependent variable (house price)


# STEP 7: Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining and testing data split completed.")


# STEP 8: Create and train the Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

print("Model training completed.")


# STEP 9: Make predictions on test data
y_pred = model.predict(X_test)


# STEP 10: Evaluate model performance
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation Metrics:")
print("Mean Absolute Error (MAE):", mae)
print("Root Mean Squared Error (RMSE):", rmse)
print("R² Score:", r2)


# STEP 11: Visualize Actual vs Predicted Prices
plt.scatter(y_test, y_pred)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()


# STEP 12: Display feature coefficients
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': model.coef_
})

print("\nFeature Coefficients:")
print(coefficients.sort_values(by='Coefficient', ascending=False))


# STEP 13: Save the trained model
joblib.dump(model, "house_price_model.pkl")
print("\nModel saved as house_price_model.pkl")