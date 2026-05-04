# BTC_Prediction_Model

A sophisticated machine learning model designed to predict market price movements.

## Overview

This project implements a multi-model ensemble approach to short-term price direction prediction. It leverages technical indicators, order flow microstructure, and market regime detection features to provide high-probability signals.

### Key Features

*   **Multi-Model Ensemble**: Combines Gradient Boosting (XGBoost, LightGBM), Random Forest, and calibrated Logistic Regression.
*   **Microstructure Analysis**: Features extracted from order flow and liquidity shocks.
*   **Regime Detection**: Dynamic adjustment based on market volatility and trend regimes.
*   **Walk-Forward Validation**: Robust training pipeline that prevents look-ahead bias and simulates real-world performance.
*   **Automated Telegram Integration**: Real-time signal delivery with confidence thresholds.

---

## 🚀 Getting Started

To get started with the project, follow these instructions:

### Prerequisites

*   Python 3.10 or higher
*   Pip (Python package installer)

### 1. Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/satish05112003/BTC_Prediction_Model.git
    cd BTC_Prediction_Model
    ```

2.  Install the required dependencies:
    ```bash
    pip install -r requirements.txt
    ```

3.  Set up environment variables:
    *   Create a `.env` file in the root directory.
    *   Add your `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`.
    *   (Optional) Add Binance API keys if you plan to use restricted endpoints.

---

## 🛠️ Usage

### Training Models

To train the models from scratch:
```bash
python main.py --train
```
This will run the full pipeline: data loading, feature engineering, walk-forward training, calibration, and ensemble building.

### Running Live Predictions

To start the live prediction engine:
```bash
python main.py --live
```
The system will warm up by fetching historical cold data, then connect to real-time streams to emit signals.

### Backtesting

To run a backtest on historical data:
```bash
python main.py --backtest
```

---

## 📁 Project Structure

*   `main.py`: Main entry point for all commands.
*   `config/`: Configuration management and environment loading.
*   `features/`: Feature engineering and technical indicator logic.
*   `live/`: Real-time data streaming and prediction loops.
*   `models/`: Training logic and saved model artifacts.
*   `tg_bot/`: Telegram bot interface.
*   `utils/`: Shared utilities (logging, data loading).

---

## ⚙️ Configuration

System parameters can be adjusted in `config/settings.yaml`. This includes:
*   Model hyperparameters
*   Feature selection counts
*   Confidence thresholds for signals
*   Timeframe settings

---

## ⚠️ Disclaimer

This system is for **informational and research purposes only**. It does not execute trades automatically. Trading cryptocurrencies involves significant risk. Always perform your own due diligence.
