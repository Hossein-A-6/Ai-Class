
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Create Dataset
data = {
    'Hours': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'Score': [15, 20, 35, 40, 50, 55, 65, 75, 85, 95]
}

df = pd.DataFrame(data)

# Features and Target
X = df[['Hours']]
y = df['Score']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluate Model
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Predict New Value
new_value = pd.DataFrame({'Hours': [7.5]})
prediction = model.predict(new_value)

print("Predicted Score:", prediction[0])

# Plot Results
plt.scatter(X, y, color='blue', label='Actual Data')
plt.plot(X, model.predict(X), color='red', label='Regression Line')

plt.xlabel('Hours')
plt.ylabel('Score')
plt.title('Linear Regression')
plt.legend()
plt.show()
