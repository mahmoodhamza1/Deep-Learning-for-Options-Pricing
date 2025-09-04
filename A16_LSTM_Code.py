import numpy as np
import pandas as pd
import tensorflow as tf
import random
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error

# Optimized LSTM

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
df_filtered = df_filtered[(df_filtered["Stock Price"] > df_filtered["Stock Price"].quantile(0.01)) & 
                          (df_filtered["Stock Price"] < df_filtered["Stock Price"].quantile(0.99))]

# Normalize features
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(df_filtered[features])

# Normalize target
y = df_filtered[target].values.reshape(-1, 1)
y_scaler = MinMaxScaler()
y_scaled = y_scaler.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)


X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

# Optimized hyperparameters from Optuna
LSTM_UNITS = 91
DROPOUT_RATE = 0.10253047703201713
LEARNING_RATE = 0.00020198151939412813
EPOCHS = 50
BATCH_SIZE = 32


model = Sequential([
    LSTM(LSTM_UNITS, return_sequences=True, input_shape=(1, X_train.shape[2])),
    Dropout(DROPOUT_RATE),
    LSTM(LSTM_UNITS, return_sequences=True),
    Dropout(DROPOUT_RATE),
    LSTM(LSTM_UNITS, return_sequences=True),
    Dropout(DROPOUT_RATE),
    LSTM(LSTM_UNITS, return_sequences=False),
    Dropout(DROPOUT_RATE),
    Dense(25, activation="relu"),
    Dense(1)
])


optimizer = Adam(learning_rate=LEARNING_RATE)
model.compile(optimizer=optimizer, loss="mean_squared_error")


early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)


history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                    validation_data=(X_test, y_test), callbacks=[early_stopping], verbose=1)


y_pred_opt = model.predict(X_test)
y_pred_opt = y_scaler.inverse_transform(y_pred_opt)
y_test_opt = y_scaler.inverse_transform(y_test)


mse = mean_squared_error(y_test_opt, y_pred_opt)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_opt, y_pred_opt) 

print(f"Mean Squared Error (MSE): {mse}")
print(f"Root Mean Squared Error (RMSE): {rmse}")
print(f"Mean Absolute Error (MAE): {mae}")


comparison_df = pd.DataFrame({
    "Stock Price": df_filtered.iloc[-len(y_test_opt):]["Stock Price"].values,
    "Strike": df_filtered.iloc[-len(y_test_opt):]["Strike"].values,
    "Time to Expiration (Days)": df_filtered.iloc[-len(y_test_opt):]["Time to Expiration (Days)"].values,
    "Call/Put": df_filtered.iloc[-len(y_test_opt):]["Call/Put"].values,
    "Actual Last Trade Price": y_test_opt.flatten(),
    "LSTM Predicted Price": y_pred_opt.flatten()
})

calls = comparison_df[comparison_df["Call/Put"] == 1].head(3)
puts = comparison_df[comparison_df["Call/Put"] == 0].head(3)

print(pd.concat([calls, puts]))



# Original LSTM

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


df_filtered = df_filtered[(df_filtered["Stock Price"] > df_filtered["Stock Price"].quantile(0.01)) & 
                          (df_filtered["Stock Price"] < df_filtered["Stock Price"].quantile(0.99))]


scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(df_filtered[features])


y = df_filtered[target].values.reshape(-1, 1)
y_scaler = MinMaxScaler()
y_scaled = y_scaler.fit_transform(y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_scaled, test_size=0.2, random_state=42)


X_train = X_train.reshape((X_train.shape[0], 1, X_train.shape[1]))
X_test = X_test.reshape((X_test.shape[0], 1, X_test.shape[1]))

# LSTM hyperparameters
LSTM_UNITS = 50
DROPOUT_RATE = 0.2
LEARNING_RATE = 0.0005
EPOCHS = 50
BATCH_SIZE = 32


model = Sequential([
    LSTM(LSTM_UNITS, return_sequences=True, input_shape=(1, X_train.shape[2])),
    Dropout(DROPOUT_RATE),
    LSTM(LSTM_UNITS, return_sequences=True),
    Dropout(DROPOUT_RATE),
    LSTM(LSTM_UNITS, return_sequences=True),
    Dropout(DROPOUT_RATE),
    LSTM(LSTM_UNITS, return_sequences=False),
    Dropout(DROPOUT_RATE),
    Dense(25, activation="relu"),
    Dense(1)
])


optimizer = Adam(learning_rate=LEARNING_RATE)
model.compile(optimizer=optimizer, loss="mean_squared_error")


early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)


history = model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE,
                    validation_data=(X_test, y_test), callbacks=[early_stopping], verbose=1)


y_pred_orig = model.predict(X_test)
y_pred_orig = y_scaler.inverse_transform(y_pred_orig)
y_test_orig = y_scaler.inverse_transform(y_test)


mse = mean_squared_error(y_test_orig, y_pred_orig)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test_orig, y_pred_orig)


print(f"Mean Squared Error (MSE): {mse}")
print(f"Root Mean Squared Error (RMSE): {rmse}")
print(f"Mean Absolute Error (MAE): {mae}")


comparison_df = pd.DataFrame({
    "Stock Price": df_filtered.iloc[-len(y_test_orig):]["Stock Price"].values,
    "Strike": df_filtered.iloc[-len(y_test_orig):]["Strike"].values,
    "Time to Expiration (Days)": df_filtered.iloc[-len(y_test_orig):]["Time to Expiration (Days)"].values,
    "Call/Put": df_filtered.iloc[-len(y_test_orig):]["Call/Put"].values,
    "Actual Last Trade Price": y_test_orig.flatten(),
    "LSTM Predicted Price": y_pred_orig.flatten()
})


calls = comparison_df[comparison_df["Call/Put"] == 1].head(3)
puts = comparison_df[comparison_df["Call/Put"] == 0].head(3)
print(pd.concat([calls, puts]))


# Plot
import matplotlib.pyplot as plt
import seaborn as sns


# Calculating absolute errors
abs_errors_orig = np.abs(y_test_orig.flatten() - y_pred_orig.flatten())
abs_errors_opt = np.abs(y_test_opt.flatten() - y_pred_opt.flatten())

# Combining into single DataFrame
box_df = pd.DataFrame({
    "Absolute Error": np.concatenate([abs_errors_orig, abs_errors_opt]),
    "Model": ["Original LSTM"] * len(abs_errors_orig) + ["Optimized LSTM"] * len(abs_errors_opt)
})


plt.figure(figsize=(10, 6))
sns.boxplot(data=box_df, x="Model", y="Absolute Error")
plt.title("Distribution of Absolute Errors", fontsize= 16)   
plt.xlabel("Model", fontsize= 14)
plt.ylabel("Absolute Error", fontsize= 14) 
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)  
plt.grid(True)
plt.tight_layout()
plt.show()


# Calculating residuals
residuals_orig = y_test_orig.flatten() - y_pred_orig.flatten()
residuals_opt = y_test_opt.flatten() - y_pred_opt.flatten()


plt.figure(figsize=(12, 6))
plt.scatter(y_test_orig.flatten(), residuals_orig, alpha=0.5, label='Original LSTM', color='blue')
plt.scatter(y_test_opt.flatten(), residuals_opt, alpha=0.5, label='Optimized LSTM', color='orange')
plt.axhline(y=0, color='black', linestyle='--')
plt.title("Residuals vs Actual Price", fontsize=18) 
plt.xlabel("Actual Option Price", fontsize=16)
plt.ylabel("Prediction Residual (Actual - Predicted)", fontsize=16) 
plt.legend(fontsize=16)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.grid(True)
plt.tight_layout() 
plt.show()
