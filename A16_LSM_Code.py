import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import time
from joblib import Parallel, delayed
from sklearn.preprocessing import MinMaxScaler
import random

random.seed(12) # To repproduce the similar results

# LSM Monte Carlo option pricing function (Longstaff and Schartz Model
def lsm_option_pricing(S, K, T, r, sigma, n_steps, n_simulations, option_type="call", delta=0, gamma=0, theta=0):
    dt = T / n_steps  # Time step size
    discount_factor = np.exp(-r * dt)  # Discounting factor
    
    # Setting small thresholds not to run in error because of zero values
    delta = delta if delta != 0 else 1e-6
    gamma = gamma if gamma != 0 else 1e-6
    theta = theta if theta != 0 else 1e-6

    # Simulating multiple paths for the stock price
    price_paths = np.zeros((n_simulations, n_steps))
    price_paths[:, 0] = S 
    
    # Simulating paths using Geometric Brownian Motion (GBM)
    for i in range(1, n_steps):
        shock = np.random.normal(loc=(r - 0.5 * sigma ** 2) * dt, scale=sigma * np.sqrt(dt), size=n_simulations)
        price_paths[:, i] = price_paths[:, i - 1] * np.exp(shock)
        
        # Adjusting the stock price sensitivity (Delta)
        price_paths[:, i] += delta * (price_paths[:, i] - price_paths[:, i-1])
        
        # Adjusting Gamma
        max_price_change = 500  
        price_paths[:, i] += gamma * np.clip((price_paths[:, i] - price_paths[:, i-1]) ** 2, -max_price_change, max_price_change)
        
        # Adjusting for time decay (Theta)
        price_paths[:, i] -= theta * dt
        
        # Makin sure no NA values in price paths 
        if np.any(np.isnan(price_paths[:, i])):
            price_paths[:, i] = np.nan_to_num(price_paths[:, i])  
    
    # Initialization the payoff matrix 
    payoffs = np.zeros_like(price_paths)
    if option_type == "call":
        payoffs[:, -1] = np.maximum(0, price_paths[:, -1] - K)  # payoff for call
    elif option_type == "put":
        payoffs[:, -1] = np.maximum(0, K - price_paths[:, -1])  # payoff for put
    
    for t in range(n_steps - 2, -1, -1):
        # Identifying the in the money paths 
        in_the_money = payoffs[:, t + 1] > 0
        
        # regressing future payoffs on the current stock price for in the money paths
        if np.any(in_the_money):
            # Using Linear Reg to estimate the continuation value
            reg = LinearRegression()
            reg.fit(price_paths[in_the_money, t].reshape(-1, 1), 
                    payoffs[in_the_money, t + 1] * np.exp(-r * dt))
            continuation_value = reg.predict(price_paths[:, t].reshape(-1, 1))
            
            # Choosing the max b/w exercising or continuing the option
            if option_type == "call":
                payoffs[:, t] = np.maximum(price_paths[:, t] - K, continuation_value)  # call 
            elif option_type == "put":
                payoffs[:, t] = np.maximum(K - price_paths[:, t], continuation_value)  # put
    
    # The final option price 
    option_price = np.mean(payoffs[:, 0]) * np.exp(-r * T)
    return option_price

# Path to the dataset
file_path = r"C:\Users\fouzl\OneDrive\Documents\Winter 2025\Final_Project_AMOD 5610Y\Cleaned_Options_Data.csv"
updated_data = pd.read_csv(file_path)

# Removing zero from Stock Price, Last Trade Price, and Avg Implied Volatility

updated_data = updated_data[(updated_data['Stock Price'] > 0) & (updated_data['Last Trade Price'] > 0) & (updated_data['Avg Implied Volatility'] > 0)]

# Removal  outliers via  IQR technique
def remove_outliers(df, column_name):
    Q1 = df[column_name].quantile(0.25)
    Q3 = df[column_name].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return df[(df[column_name] >= lower_bound) & (df[column_name] <= upper_bound)]

updated_data = remove_outliers(updated_data, 'Last Trade Price')

#  configurations to test for the LSM model manually set to run
configs = [
    {'sample_size': 2000, 'n_steps': 100, 'n_simulations': 2500, 'color': 'blue', 'label': 'Configuration 1'},
    {'sample_size': 5000, 'n_steps': 252, 'n_simulations': 5000, 'color': 'orange', 'label': 'Configuration 2 (Baseline)'},
    {'sample_size': 10000, 'n_steps': 500, 'n_simulations': 10000, 'color': 'green', 'label': 'Configuration 3'}
]

# Storing results obtained 
results = []

#  Storing error for error dist plot
all_errors = []

# Initialize lists for error trends over time for performance loss not in the paper
mse_list, rmse_list, mae_list = [], [], []

# function to run sims through different configs
for config in configs:
    print(f"Running simulation for n_steps={config['n_steps']} and n_simulations={config['n_simulations']}")
    
    sampled_data = updated_data.sample(n=config['sample_size'], random_state=None).copy()
    
    # Min max Scaling
    scaler = MinMaxScaler()
    sampled_data[['Stock Price', 'Strike', 'Avg Implied Volatility']] = scaler.fit_transform(
        sampled_data[['Stock Price', 'Strike', 'Avg Implied Volatility']])
    
    # Handling missing or zero values in Delta, Gamma, and Theta by setting small positive value
    sampled_data['Delta'] = sampled_data['Delta'].replace(0, 1e-6)
    sampled_data['Gamma'] = sampled_data['Gamma'].replace(0, 1e-6)
    sampled_data['Theta'] = sampled_data['Theta'].replace(0, 1e-6)

    # To measure execution time
    start_time = time.time()

    # Application the LSM Monte carlo sim to the sampled data
    def run_simulation(row):
        return lsm_option_pricing(
            row['Stock Price'],  # Stock Price
            row['Strike'],  # Strike Price
            row['Time to Expiration (Days)'] / 365,  
            0.0595,  # Fixed risk-free rate
            row['Avg Implied Volatility'],  
            config['n_steps'], config['n_simulations'], 
            option_type="call" if row['Call/Put'].lower() == "c" else "put",
            delta=row['Delta'],
            gamma=row['Gamma'],
            theta=row['Theta']
        )

    sampled_data['LSM Price'] = Parallel(n_jobs=-1)(delayed(run_simulation)(row) for _, row in sampled_data.iterrows())

    # Scaling back for LSM Price to make it comparable
    sampled_data['LSM Price'] = sampled_data['LSM Price'] * (scaler.data_max_[0] - scaler.data_min_[0]) + scaler.data_min_[0]

    # time calculation
    end_time = time.time()
    execution_time = end_time - start_time

    # Calculatation of acc metrics
    actual_prices = sampled_data['Last Trade Price']  # Actual market price (Last Trade Price)
    simulated_prices = sampled_data['LSM Price']

    # RMSE (Root Mean Squared Error)
    rmse = np.sqrt(mean_squared_error(actual_prices, simulated_prices))

    # MSE (Mean Squared Error)
    mse = mean_squared_error(actual_prices, simulated_prices)

    # MAE (Mean Absolute Error)
    mae = mean_absolute_error(actual_prices, simulated_prices)

    # Saving results
    results.append({'config': config, 'rmse': rmse, 'mse': mse, 'mae': mae, 'execution_time': execution_time})

    # All errors for the combined error dist plot
    all_errors.extend(actual_prices - simulated_prices)

    # Collect error metrics for loss plots (for each configuration)
    mse_list.append(mse)
    rmse_list.append(rmse)
    mae_list.append(mae)

    # Calculating percentage within +- 10% threshold of linear reg line
    within_threshold = np.abs(actual_prices - simulated_prices) <= (0.10 * actual_prices)
    percentage_within_threshold = np.mean(within_threshold) * 100
    percentage_outside_threshold = 100 - percentage_within_threshold

    # Output  results for the threshold percentages
    print(f"Percentage of points within ±10% threshold: {percentage_within_threshold:.2f}%")
    print(f"Percentage of points outside ±10% threshold: {percentage_outside_threshold:.2f}%")

    # Show the first 5 random rows from the sampled data
    print(f"Sample of 5 random rows for {config['label']}:")
    sample_rows = sampled_data[['Symbol', 'Stock Price', 'Last Trade Price', 'LSM Price']].head(5)
    print(sample_rows)

    # Show the error dist for this config
    plt.figure(figsize=(10, 6))
    plt.hist(actual_prices - simulated_prices, bins=50, color=config['color'], edgecolor='black')
    plt.title(f'Error Distribution for {config["label"]}', fontsize=12)
    plt.xlabel('Error', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.grid(True)
    plt.savefig(f"Error_Distribution_{config['label']}.png")
    plt.show()

    # Scatter plot with linear regregression line (Actual vs Predicted)
    plt.figure(figsize=(10, 6))
    plt.scatter(actual_prices[within_threshold], simulated_prices[within_threshold], color='green', label='Within ±10% Error', s=15)
    plt.scatter(actual_prices[~within_threshold], simulated_prices[~within_threshold], color='red', label='Outside ±10% Error', s=15)
    plt.plot([0, max(actual_prices)], [0, max(simulated_prices)], color='blue', linestyle='--', linewidth=4)
    plt.title(f'Actual vs Predicted LSM Price for {config["label"]}', fontsize=16)
    plt.xlabel('Actual Last Trade Price', fontsize=14)
    plt.ylabel('LSM Predicted Price', fontsize=14)
    plt.legend()
    plt.grid(True)
    plt.savefig(f"Scatter_Plot_{config['label']}.png")
    plt.show()

# Show results for all configs
for result in results:
    print(f"Configuration: {result['config']}")
    print(f"RMSE: {result['rmse']}")
    print(f"MSE: {result['mse']}")
    print(f"MAE: {result['mae']}")
    print(f"Execution Time: {result['execution_time']} seconds")
    print("-" * 50)


# Show  error trend for acc metrics t.figure(figsize=(10, 6))
plt.plot(mse_list, label='MSE', color='blue')
plt.plot(rmse_list, label='RMSE', color='green')
plt.plot(mae_list, label='MAE', color='red')
plt.title('Error Metrics Over Time (Configurations)')
plt.xlabel('Simulation Number', fontsize=12)
plt.ylabel('Error', fontsize=12)
plt.legend()
plt.grid(True)
plt.savefig("Error_Metrics_Over_Time.png")
plt.show()
