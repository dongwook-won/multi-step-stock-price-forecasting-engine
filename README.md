# Multi-Step Stock Price Forecast Engine

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-FF6F00.svg)](https://www.tensorflow.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-green.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Production-ready multi-step ahead stock price forecasting system using lag-window supervised learning with **XGBoost**, **LSTM**, and **GRU** models.

## Overview

This engine predicts future closing prices over a configurable horizon (multi-step forecasting) by learning from rolling lag-windows of historical OHLCV data. It supports three model architectures for comparative evaluation and includes an interactive tkinter GUI for exploratory analysis.

## Tech Stack

| Component | Technology |
|-----------|------------|
| Gradient Boosting | XGBoost, MultiOutputRegressor |
| Deep Learning | TensorFlow/Keras (LSTM, GRU) |
| Data & ML Utils | pandas, numpy, scikit-learn |
| Visualization | matplotlib |
| GUI | tkinter |

## Key Features

- **Lag-window supervised learning**: Converts time series into (X, y) pairs with configurable `n_lags` and `horizon`
- **Multi-step forecasting**: Predicts t+1 through t+horizon in a single forward pass
- **Three model architectures**: XGBoost (ensemble), LSTM, GRU (RNN-based)
- **Date-range train/test splits**: Preserves temporal ordering for realistic evaluation
- **Interactive GUI**: Select tickers (NVIDIA, Tesla, Apple), adjust train range, and compare models
- **Relative paths**: All data paths use `./data/` for portability across environments

## Project Structure

```
├── stock-forecast-engine.ipynb   # Main notebook (XGBoost, LSTM, GRU + GUI)
├── data/
│   ├── NVIDIA_STOCK.csv
│   ├── TESLA.csv
│   └── apple_stock.csv
├── requirements.txt
└── README.md
```

## Quick Start

### 1. Clone & setup

```bash
git clone https://github.com/YOUR_USERNAME/multi-step-stock-forecast-xgb-lstm-gru.git
cd multi-step-stock-forecast-xgb-lstm-gru
pip install -r requirements.txt
```

### 2. Run the notebook

```bash
jupyter notebook stock-forecast-engine.ipynb
```

Execute cells in order. The notebook includes:
- Data loading and preprocessing
- XGBoost multi-step model training and visualization
- LSTM and GRU model definitions with EarlyStopping
- Interactive tkinter GUI for live experimentation

### 3. Run the GUI standalone

Run the final cell that launches `StockGUI` to select a ticker, set train range, choose model (XGBoost/LSTM/GRU), and view predictions.

## Results / Evaluation

- **XGBoost**: Fast training, interpretable feature importance; strong baseline for tabular lag features
- **LSTM / GRU**: Capture sequential dependencies; GRU typically trains faster with comparable performance
- **Metrics**: MSE, MAE used in model training; visualization of actual vs predicted close prices for qualitative assessment

Example meta from training (NVIDIA, 2018–2023):

```
train_start: 2018-01-02, train_end: 2023-12-31
n_lags: 20, horizon: 5, n_samples: 1488
```

## Data Format

CSV files in `data/` must include columns: `Date`, `Close`, `Open`, `High`, `Low`, `Volume`, `Adj Close`. NVIDIA/Tesla formats are handled via loader functions in the notebook.

## License

MIT
