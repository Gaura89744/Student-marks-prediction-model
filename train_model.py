import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib
import os


# --------------------------------
# 1. Load dataset
# --------------------------------

data = pd.read_csv("dataset/student_data.csv")

print("Dataset loaded successfully!")
print(data.head())


# --------------------------------
# 2. Separate features and target
# --------------------------------

X = data[
    [
        "study_hours",
        "attendance",
        "previous_score",
        "assignment_score",
        "sleep_hours",
        "extracurricular"
    ]
]

y = data["final_score"]


# --------------------------------
# 3. Split dataset
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# --------------------------------
# 4. Create ML model
# --------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)


# --------------------------------
# 5. Train model
# --------------------------------

model.fit(X_train, y_train)

print("Model trained successfully!")


# --------------------------------
# 6. Make predictions
# --------------------------------

y_pred = model.predict(X_test)


# --------------------------------
# 7. Evaluate model
# --------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("----------------")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)


# --------------------------------
# 8. Save model
# --------------------------------

os.makedirs("model", exist_ok=True)

joblib.dump(model, "model/student_model.pkl")

print("\nModel saved successfully!")    