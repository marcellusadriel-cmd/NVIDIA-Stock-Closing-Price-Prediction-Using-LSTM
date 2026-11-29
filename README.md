# NVIDIA (NVDA) Stock Price Prediction Using LSTM

This documentation outlines the implementation of a deep learning model based on **Long Short-Term Memory (LSTM)** to predict the daily closing price of NVIDIA Corporation stock using Google Colab.

---

## 1. Introduction
Time-series forecasting in financial markets is a major challenge in data analysis due to the dynamic, non-linear nature of stock price movements and their reliance on historical trends. Standard neural network architectures often struggle to capture long-term sequential dependencies because of the vanishing gradient problem.

This project applies the **Long Short-Term Memory (LSTM)** architecture—an advanced variant of Recurrent Neural Networks (RNN) equipped with memory gating mechanisms (forget, input, and output gates)—to learn historical stock price patterns and forecast the closing price for the next trading day.

---

## 2. Case Description
* **Problem Statement:** Predicting the closing price of NVIDIA stock on the next trading day based on historical price movements over the previous **30 trading days** (sliding window with look_back = 30).
* **Objective:** Building a sequential LSTM-based model capable of recognizing historical price trend patterns of NVDIA stock and evaluating its prediction accuracy on unseen test data.
* **Workflow:**
  1. Automated retrieval of historical stock data via the Yahoo Finance API.
  2. Data normalization to a [0, 1] scale using MinMaxScaler.
  3. Construction of sequential data windows (30 days as input $X$, day 31 as target $y$) split into **80% training data** and **20% testing data**.
  4. Training the LSTM model architecture and evaluating prediction performance using error metrics and visual plots.

---

## 3. Data Description
* **Data Source:** Yahoo Finance (NVIDIA Corporation), accessed directly via the yfinance library.
* **Data Link:** https://finance.yahoo.com/quote/NVDA/history/
* **Time Range:** January 1, 2020 to January 1, 2026 (daily data across active trading days).
* **Dataset Attributes:**
  * Date: Trading transaction date (time-series index).
  * Open: Opening stock price for the day (USD).
  * High: Highest stock price for the day (USD).
  * Low: Lowest stock price for the day (USD).
  * Close: Closing stock price for the day (USD) — **used as the primary modeling feature**.
  * Volume: Total number of shares traded.

---

## 4. Performance Analysis
* **Model Configuration:**
  * **Architecture:** 1 LSTM(50, activation='relu') layer followed by 1 Dense(1) output layer.
  * **Optimizer & Loss Function:** Adam optimizer with Mean Squared Error (MSE) loss.
  * **Training Parameters:** epochs = 30, batch_size = 32, look_back = 30.
* **Result Analysis:**
  * **Training Convergence:** The MSE loss consistently decreases across the 30 epochs, demonstrating that the model effectively learns stock price trend patterns without suffering from vanishing gradients.
  * **Actual vs. Predicted Curve Comparison:** On the evaluation chart, both the training prediction curve (green) and testing prediction curve (red) closely track the trajectory of the actual stock price (blue), including during sustained upward trends in NVIDA.
  * **Limitations:** Because the model relies solely on a univariate feature with a 30-day look-back window, a slight lag may appear during sudden, extreme daily volatility triggered by external market news.

---

## 5. Coding
The complete implementation can be downloaded from Code.ipynb or executed directly in Google Colab:
* **Google Colab Link:** https://colab.research.google.com/drive/1A3x_tPRrvR1Px8vl2vKQSvwKm6GJtODD?usp=sharing
