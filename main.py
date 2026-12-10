
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping

# Create output directories
os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("=" * 55)
print("ANN - HOUSE PRICE PREDICTION")
print("=" * 55)

# 1. Load California Housing dataset
print("\nLoading California Housing dataset...")

housing = fetch_california_housing()
X = housing.data
y = housing.target

print("Dataset loaded successfully!")
print("Input shape:", X.shape)
print("Target shape:", y.shape)
print("Features:", housing.feature_names)

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 3. Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nTraining samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

# 4. Build ANN model
model = Sequential([
    Input(shape=(X_train.shape[1],)),
    Dense(128, activation="relu"),
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(1, activation="linear")
])

# 5. Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="mean_squared_error",
    metrics=["mean_absolute_error"]
)

print("\nANN Model Summary:")
model.summary()

# 6. Early stopping
early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True
)

# 7. Train model
print("\nTraining the ANN model...")

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=50,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

# 8. Evaluate model
test_loss, test_mae = model.evaluate(X_test, y_test, verbose=0)

y_pred = model.predict(X_test, verbose=0).flatten()

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 55)
print("MODEL EVALUATION")
print("=" * 55)
print(f"Test Loss (MSE): {test_loss:.4f}")
print(f"MAE:             {mae:.4f}")
print(f"MSE:             {mse:.4f}")
print(f"RMSE:            {rmse:.4f}")
print(f"R2 Score:        {r2:.4f}")

# 9. Save metrics
with open("outputs/metrics.txt", "w") as f:
    f.write("ANN HOUSE PRICE PREDICTION - RESULTS\n")
    f.write("=" * 40 + "\n")
    f.write(f"Test Loss (MSE): {test_loss:.4f}\n")
    f.write(f"MAE: {mae:.4f}\n")
    f.write(f"MSE: {mse:.4f}\n")
    f.write(f"RMSE: {rmse:.4f}\n")
    f.write(f"R2 Score: {r2:.4f}\n")
    f.write(f"Epochs trained: {len(history.history['loss'])}\n")

# 10. Plot training and validation loss
plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("ANN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/loss_graph.png", dpi=300)
plt.close()

# 11. Actual vs predicted house prices
plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.4)
min_value = min(y_test.min(), y_pred.min())
max_value = max(y_test.max(), y_pred.max())
plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    "r--",
    label="Perfect Prediction"
)
plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted.png", dpi=300)
plt.close()

# 12. Residual plot
residuals = y_test - y_pred

plt.figure(figsize=(8, 5))
plt.scatter(y_pred, residuals, alpha=0.4)
plt.axhline(y=0, color="red", linestyle="--")
plt.title("Residual Plot")
plt.xlabel("Predicted House Value")
plt.ylabel("Residual")
plt.grid(True)
plt.tight_layout()
plt.savefig("outputs/residual_plot.png", dpi=300)
plt.close()

# 13. Save sample predictions
results = pd.DataFrame({
    "Actual Price (100k USD)": y_test[:20],
    "Predicted Price (100k USD)": y_pred[:20],
    "Absolute Error": np.abs(y_test[:20] - y_pred[:20])
})

results.to_csv("outputs/sample_predictions.csv", index=False)

print("\nSample Predictions:")
print(results.head(10).to_string(index=False))

# 14. Save trained model and scaler
model.save("models/house_price_ann.keras")
joblib.dump(scaler, "models/standard_scaler.pkl")

print("\nModel and scaler saved successfully!")

print("\nGenerated output files:")
for filename in os.listdir("outputs"):
    print("-", filename)

print("\nEXPERIMENT 3 COMPLETED SUCCESSFULLY!")
