# Optimizing Deep Learning Models for Options Pricing

This project was my **master’s final research project**.  
It explores the use of **deep learning models (LSTM & GRU)** for option pricing and compares them against the classical **Least Squares Monte Carlo (LSM)** method.  

The work demonstrates how advanced sequence models can improve pricing accuracy for financial derivatives by learning complex temporal dependencies in stock price data.

---

## 📄 Project Overview

Options pricing has traditionally relied on analytical or simulation-based methods such as **Black–Scholes** or **Least Squares Monte Carlo (LSM)**.  
While powerful, these approaches struggle to fully capture **non-linear dependencies, volatility dynamics, and feature interactions** in modern markets.

This project applies **Recurrent Neural Networks (RNNs)**—specifically **Long Short-Term Memory (LSTM)** and **Gated Recurrent Unit (GRU)** networks—to learn option pricing directly from market data, with a focus on:

- Comparing **baseline LSM** vs. **deep learning architectures**.  
- Incorporating **Greeks (Delta, Gamma, Theta, Vega, Rho)** as input features.  
- Evaluating models on accuracy and error metrics such as **MAE, MSE, and RMSE**.  
- Testing the effect of hyperparameters, dropout, and early stopping.  

---

## ⚙️ Methodology

### 1. Data Preparation
- Historical **options data** collected from the London Stock Exchange.  
- Features included **stock price, strike price, time to maturity, volatility**, and **Greeks**.  
- Preprocessing steps:
  - Encoded categorical variables with `LabelEncoder`.  
  - Normalized numerical features with `MinMaxScaler`.  
  - Split into training, validation, and test sets.

### 2. Baseline: Least Squares Monte Carlo (LSM)
- Implemented using **Geometric Brownian Motion** to simulate stock price paths.  
- Regression backsteps with polynomial fitting for continuation values.  
- Provided benchmark results for comparison with neural networks.

### 3. Deep Learning Models
- **LSTM**:
  - 4 stacked layers with dropout (30%) and early stopping.  
  - Optimized with Adam optimizer (learning rate = 0.001).  
  - Trained for 50–75 epochs with tuned batch sizes.  

- **GRU**:
  - Similar architecture with fewer parameters for efficiency.  
  - Trained and validated under the same conditions as LSTM.  

### 4. Evaluation
- Models evaluated using:
  - **Mean Absolute Error (MAE)**  
  - **Mean Squared Error (MSE)**  
  - **Root Mean Squared Error (RMSE)**  
- Visualized residuals and error distributions.  
- Compared training vs. validation loss to monitor overfitting.

---

## 📊 Results

- **LSM** served as a strong baseline, but errors increased with higher volatility and deeper moneyness.  
- **GRU** outperformed LSM in capturing some non-linear patterns, but struggled with longer time horizons.  
- **Optimized LSTM** consistently delivered **the best performance**, reducing pricing errors by more than **10% compared to baseline LSM**.  
- Incorporating **Greeks as features** significantly boosted accuracy.  

Full details, figures, and analysis are available in the [Final Report (PDF)](./A16-%20BigData_Final%20Project%20Report.pdf). 

---

## 📂 Repository Contents
- A16_LSM_Code.py # Least Squares Monte Carlo baseline
- A16_LSTM_Code.py # LSTM model for option pricing
- A16_GRU_Code.py # GRU model for option pricing
- A16- BigData_Final Project Report.pdf # Full report
