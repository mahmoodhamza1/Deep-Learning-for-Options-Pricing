import numpy as np
import pandas as pd
import tensorflow as tf
import random
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Optimized GRU 

# Random seed for reproducibility
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

# dataset
file_path = "C:/HAMZA/Trent Academics/Final Research Project/Cleaned_Options_Data.csv"
df = pd.read_csv(file_path)

# Selecting relevant features 
greek_features = ["Delta", "Gamma", "Vega", "Theta", "Rho"]
features = ["Stock Price", "Strike", "Time to Expiration (Days)", "Avg Implied Volatility", "Call/Put"] + greek_features
target = "Last Trade Price"

# Droping missing values
df_filtered = df.dropna(subset=features + [target]).copy()

# Encode Call/Put as binary
df_filtered["Call/Put"] = LabelEncoder().fit_transform(df_filtered["Call/Put"])   

# Filter out extreme stock prices
df_filtered = df_filtered[
    (df_filtered["Stock Price"] > df_filtered["Stock Price"].quantile(0.01)) &
    (df_filtered["Stock Price"] < df_filtered["Stock Price"].quantile(0.99))
]

# Normalize features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(df_filtered[features])

y = df_filtered[target].values.reshape(-1, 1)
y_scaler = MinMaxScaler()
y_scaled = y_scaler.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)
X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

# Optimized hyperparameters from Optuna 
best_units = 118
best_dropout = 0.109
best_lr = 0.0033


model = Sequential([
    GRU(best_units, return_sequences=True, input_shape=(1, X_train.shape[2])),
    Dropout(best_dropout),
    GRU(best_units, return_sequences=True),
    Dropout(best_dropout),
    GRU(best_units, return_sequences=True),
    Dropout(best_dropout),
    GRU(best_units, return_sequences=False),
    Dropout(best_dropout),
    Dense(25, activation="relu"),
    Dense(1)
])


optimizer = Adam(learning_rate=best_lr)
model.compile(optimizer=optimizer, loss='mean_squared_error')


early_stopping = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)


history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping],
    verbose=1
)


y_pred = model.predict(X_test)
y_pred_rescaled = y_scaler.inverse_transform(y_pred)
y_test_rescaled = y_scaler.inverse_transform(y_test)


mse = mean_squared_error(y_test_rescaled, y_pred_rescaled)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_rescaled, y_pred_rescaled)

print(f"Mean Squared Error (MSE): {mse}")
print(f"Root Mean Squared Error (RMSE): {rmse}")
print(f"Mean Absolute Error (MAE): {mae}")


comparison_df = pd.DataFrame({
    "Stock Price": df_filtered.iloc[-len(y_test_rescaled):]["Stock Price"].values,
    "Strike": df_filtered.iloc[-len(y_test_rescaled):]["Strike"].values,
    "Time to Expiration (Days)": df_filtered.iloc[-len(y_test_rescaled):]["Time to Expiration (Days)"].values,
    "Call/Put": df_filtered.iloc[-len(y_test_rescaled):]["Call/Put"].values,
    "Actual Last Trade Price": y_test_rescaled.flatten(),
    "GRU Predicted Price": y_pred_rescaled.flatten()
})

calls = comparison_df[comparison_df["Call/Put"] == 1].head(3)
puts = comparison_df[comparison_df["Call/Put"] == 0].head(3)

print(pd.concat([calls, puts]))


# Original GRU

# Random seed for reproducibility
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

# dataset
file_path = "C:/HAMZA/Trent Academics/Final Research Project/Cleaned_Options_Data.csv"
df = pd.read_csv(file_path)

# Selecting relevant features 
greek_features = ["Delta", "Gamma", "Vega", "Theta", "Rho"]
features = ["Stock Price", "Strike", "Time to Expiration (Days)", "Avg Implied Volatility", "Call/Put"] + greek_features
target = "Last Trade Price"

# Droping missing values
df_filtered = df.dropna(subset=features + [target]).copy()

# Encode Call/Put as binary 
df_filtered["Call/Put"] = LabelEncoder().fit_transform(df_filtered["Call/Put"])


df_filtered = df_filtered[
    (df_filtered["Stock Price"] > df_filtered["Stock Price"].quantile(0.01)) &
    (df_filtered["Stock Price"] < df_filtered["Stock Price"].quantile(0.99))
]


scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(df_filtered[features])


y = df_filtered[target].values.reshape(-1, 1)
y_scaler = MinMaxScaler()
y_scaled = y_scaler.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)


X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

# GRU hyperparameters
BATCH_SIZE = 32
LEARNING_RATE = 0.0005
GRU_UNITS = 50
DROPOUT_RATE = 0.2
EPOCHS = 50


model = Sequential([
    GRU(GRU_UNITS, return_sequences=True, input_shape=(1, X_train.shape[2])),
    Dropout(DROPOUT_RATE),
    GRU(GRU_UNITS, return_sequences=True),
    Dropout(DROPOUT_RATE),
    GRU(GRU_UNITS, return_sequences=True),
    Dropout(DROPOUT_RATE),
    GRU(GRU_UNITS, return_sequences=False),
    Dropout(DROPOUT_RATE),
    Dense(25, activation="relu"),
    Dense(1)  # Linear activation
])


optimizer = Adam(learning_rate=LEARNING_RATE)
model.compile(optimizer=optimizer, loss="mean_squared_error")


early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)


history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test),
    callbacks=[early_stopping],
    verbose=1
)


y_pred = model.predict(X_test)
y_pred = y_scaler.inverse_transform(y_pred)
y_test_orig = y_scaler.inverse_transform(y_test)


mse = mean_squared_error(y_test_orig, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_orig, y_pred)

print(f"Mean Squared Error (MSE): {mse}")
print(f"Root Mean Squared Error (RMSE): {rmse}")
print(f"Mean Absolute Error (MAE): {mae}")


comparison_df = pd.DataFrame({
    "Stock Price": df_filtered.iloc[-len(y_test_orig):]["Stock Price"].values,
    "Strike": df_filtered.iloc[-len(y_test_orig):]["Strike"].values,
    "Time to Expiration (Days)": df_filtered.iloc[-len(y_test_orig):]["Time to Expiration (Days)"].values,
    "Call/Put": df_filtered.iloc[-len(y_test_orig):]["Call/Put"].values,
    "Actual Last Trade Price": y_test_orig.flatten(),
    "GRU Predicted Price": y_pred.flatten()
})


calls = comparison_df[comparison_df["Call/Put"] == 1].head(3)
puts = comparison_df[comparison_df["Call/Put"] == 0].head(3)
print(pd.concat([calls, puts]))


# Plot

import matplotlib.pyplot as plt


y_actual = y_test_rescaled.flatten()  
y_pred_gru_orig = y_pred.flatten()    
y_pred_gru_opt = y_pred_rescaled.flatten()  

# Calculating residuals
residuals_orig = y_actual - y_pred_gru_orig
residuals_opt = y_actual - y_pred_gru_opt

# Plot
plt.figure(figsize=(10, 6))
plt.scatter(y_actual, residuals_orig, alpha=0.5, label='Original GRU', color='blue')
plt.scatter(y_actual, residuals_opt, alpha=0.5, label='Optimized GRU', color='orange')
plt.axhline(0, color='black', linestyle='--')
plt.xlabel("Actual Option Price", fontsize= 14)
plt.ylabel("Prediction Residual (Actual - Predicted)", fontsize= 14)
plt.title("Residuals vs Actual Price", fontsize= 16) 
plt.legend(fontsize= 14) 
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.grid(True)
plt.show()

import seaborn as sns

# Calculating absolute errors
errors_df = pd.DataFrame({
    "Original GRU": abs(y_actual - y_pred_gru_orig),
    "Optimized GRU": abs(y_actual - y_pred_gru_opt)
})


melted = errors_df.melt(var_name="Model", value_name="Absolute Error")

# Box plot
plt.figure(figsize=(8, 6))
sns.boxplot(x="Model", y="Absolute Error", data=melted)
plt.title("Distribution of Absolute Errors")
plt.grid(True)
plt.show()

# Cumulative Error Plot
sorted_mae_orig = np.abs(y_actual - y_pred_gru_orig)
sorted_mae_opt = np.abs(y_actual - y_pred_gru_opt)

plt.figure(figsize=(10, 6))
plt.plot(np.sort(sorted_mae_orig), label="Original GRU", color='blue')
plt.plot(np.sort(sorted_mae_opt), label="Optimized GRU", color='orange')
plt.xlabel("Sample Index (sorted by error)", fontsize= 14)
plt.ylabel("Absolute Error", fontsize= 14)
plt.title("Cumulative Sorted Absolute Errors",fontsize= 16)
plt.legend(fontsize= 14) 
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.grid(True)
plt.show()

