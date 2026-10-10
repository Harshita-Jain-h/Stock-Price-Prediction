# 📈 Stock Price Prediction System

A machine learning and deep learning based **Stock Price Prediction System** that analyzes historical stock market data and predicts future stock prices using **LSTM, GRU, and ARIMA** models.

The system supports both **Fixed Dataset** and **Dynamic Data** sources, multiple markets and stocks, different historical periods, hyperparameter tuning, model evaluation, future prediction, visualization, and an interactive Streamlit web dashboard.

---

# 📊 Project Overview

Stock prices are time-series data whose values change continuously based on market conditions, economic events, company performance, investor behavior, global events, and many other factors.

This project develops a complete **Stock Price Prediction System** using three different prediction approaches:

- **LSTM (Long Short-Term Memory)**
- **GRU (Gated Recurrent Unit)**
- **ARIMA (AutoRegressive Integrated Moving Average)**

The system uses historical stock market data containing:

- Open Price
- High Price
- Low Price
- Close Price
- Trading Volume

For LSTM and GRU, these features are used to learn temporal patterns and predict the future **Close Price**.

ARIMA uses the historical **Close Price** as a univariate time series.

The project also provides an interactive web interface developed using **Streamlit**, allowing users to select the data source, market, stock, historical period, model, and prediction period.

---

# 🎯 Objectives

The main objectives of this project are:

1. To collect and preprocess historical stock market data.
2. To support both fixed and dynamically retrieved stock data.
3. To implement time-series preprocessing techniques.
4. To develop an LSTM-based stock prediction model.
5. To develop a GRU-based stock prediction model.
6. To implement an ARIMA-based statistical prediction model.
7. To perform hyperparameter tuning.
8. To evaluate prediction models using RMSE, MAE, and MAPE.
9. To generate future stock price predictions.
10. To visualize historical prices and prediction results.
11. To provide an interactive web-based prediction interface.
12. To compare different prediction approaches using a common evaluation framework.
13. To save trained models and preprocessing objects for reuse.
14. To provide a modular and maintainable project structure.

---

# ✨ Key Features

The project provides the following features:

- 📊 Historical stock price analysis
- 🇮🇳 Indian stock market support
- 🇺🇸 US stock market support
- 📁 Fixed local datasets
- 🌐 Dynamic Yahoo Finance data
- 📅 Multiple historical periods
- 🤖 LSTM prediction
- 🤖 GRU prediction
- 📈 ARIMA prediction
- ⚙️ Hyperparameter tuning
- 📏 RMSE evaluation
- 📏 MAE evaluation
- 📏 MAPE evaluation
- 🔮 Future prediction for 1, 7, 15, and 30 trading days
- 📉 Actual vs predicted visualization
- 📊 Model comparison graphs
- 📚 Training and validation loss visualization for LSTM and GRU when validation history is available
- 🖥️ Interactive Streamlit dashboard
- 💾 Saved trained models and scalers
- 🔍 Dataset verification
- ✅ Final project verification
- 🧩 Modular source-code organization

---

# 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data processing and analysis |
| NumPy | Numerical computation |
| Scikit-learn | Data preprocessing and scaling |
| TensorFlow | LSTM and GRU implementation |
| Statsmodels | ARIMA implementation |
| yfinance | Dynamic Yahoo Finance data |
| Matplotlib | Visualization |
| Plotly | Interactive visualization |
| Streamlit | Web dashboard |
| Joblib | Saving preprocessing objects |
| VS Code | Development environment |

---

# 🌎 Supported Markets

The system supports two markets:

- Indian Market
- US Market

---

## 🇮🇳 Indian Market

The supported Indian stocks are:

| Stock | Yahoo Finance Symbol |
|---|---|
| TCS | `TCS.NS` |
| Infosys | `INFY.NS` |
| Reliance Industries | `RELIANCE.NS` |
| HDFC Bank | `HDFCBANK.NS` |
| ICICI Bank | `ICICIBANK.NS` |

---

## 🇺🇸 US Market

The supported US stocks are:

| Stock | Yahoo Finance Symbol |
|---|---|
| Apple | `AAPL` |
| Microsoft | `MSFT` |
| Alphabet (Google) | `GOOGL` |
| Amazon | `AMZN` |
| NVIDIA | `NVDA` |

The application uses a predefined list of supported stocks rather than allowing arbitrary user-entered stock symbols.

---

## 📊 Data Source

The Stock Price Prediction project uses historical stock market data for training, testing, and forecasting.

## 📁 Fixed Dataset

The Fixed Dataset mode uses previously collected historical stock price data stored locally in the project.

The fixed datasets contain historical market information such as:

- Date
- Open Price
- High Price
- Low Price
- Close Price
- Adjusted Close Price
- Trading Volume

The fixed datasets are used to ensure that model training and evaluation can be reproduced consistently.

🌐 Dynamic Data

The Dynamic Data mode retrieves the latest available historical stock market data when the application is used.

This allows the system to work with more recent market information rather than relying only on the locally stored dataset.

📈 Stock Markets

The project supports predefined stocks from:

- 🇮🇳 Indian Stock Market
- 🇺🇸 US Stock Market

Only the predefined stocks available in the application can be selected.

🗓️ Historical Period

Users can select different historical periods, including:

1 Year
2 Years
3 Years
5 Years
10 Years
Custom Date Range

The selected historical data is then processed and used by the LSTM, GRU, and ARIMA models.

🔄 Data Processing

Before training the models, the collected data goes through preprocessing steps such as:

- Loading historical stock data
- Checking and cleaning the data
- Selecting the required price column
- Handling missing values
- Preparing time-series sequences
- Scaling data for deep-learning models
- Splitting data into training and testing sets

This processed data is then supplied to the prediction models.

---
## 🤖 Machine Learning Models
## 1. LSTM

Long Short-Term Memory (LSTM) is a type of Recurrent Neural Network designed to learn long-term dependencies in sequential data.

It is useful for stock price prediction because stock prices form a time series.

## 2. GRU

Gated Recurrent Unit (GRU) is another type of Recurrent Neural Network.

GRU uses gates to control information flow and is generally simpler than LSTM.

## 3. ARIMA

AutoRegressive Integrated Moving Average (ARIMA) is a statistical time-series forecasting model.

It uses autoregression, differencing, and moving averages to model time-series data.

---

## 📊 Model Evaluation

The project evaluates prediction performance using:

# RMSE

Root Mean Squared Error measures the average magnitude of prediction errors.

# MAE

Mean Absolute Error measures the average absolute difference between actual and predicted values.

# MAPE

Mean Absolute Percentage Error represents prediction error as a percentage.

---

## 📅 Supported Prediction Horizons

The application supports:

1 Day
7 Days
15 Days
30 Days

---

## 📚 Historical Data Options

Users can select:

1 Year
2 Years
3 Years
5 Years
10 Years
Custom Date Range

The application validates custom date ranges before processing the data.

---

## 📦 Installation

Create a virtual environment:

- python -m venv .venv

Activate it on Windows:

- .venv\Scripts\activate

Install all required packages:

- pip install -r requirements.txt

---

## ▶️ How to Run

Start the Streamlit application:

streamlit run app.py

The application will be available at:localhost

---

## 📊 Dashboard

The dashboard allows the user to:

- Select Fixed Dataset or Dynamic Data.
- Select Indian or US stock.
- Select a predefined stock.
- Select historical data period.
- Select prediction horizon.
- Train or load prediction models.
- Compare LSTM, GRU, and ARIMA.
- View RMSE, MAE, and MAPE.
- View prediction graphs.
- View future predicted prices.

---

## 📂 Project Structure
```text 
StockPricePrediction/
│
├── data/
│
├── models/
│
├── outputs/
│   ├── metrics/
│   ├── plots/
│   └── predictions/
│
├── app/
│   └── app.py
│
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── lstm_model.py
│   ├── gru_model.py
│   ├── arima_model.py
│   └── evaluation.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

The exact structure may vary depending on the final project version.

---

## 🎯 Project Objective

The objective of this project is to develop a stock price forecasting system and compare deep-learning models (LSTM and GRU) with a statistical time-series model (ARIMA).

---

## ⚠️ Disclaimer

This project is developed for educational and academic purposes.

Stock market predictions are uncertain and should not be considered financial advice.

---

## 🚀 Future Improvements
- 📊 More financial indicators
- 🧠 Transformer-based models
- 📈 Real-time market monitoring
- 📰 Sentiment analysis
- ☁️ Cloud deployment
- 📱 Mobile application
- 🔔 Price alerts
- 📊 Portfolio prediction

---
## 👨‍💻 Author
- Harshita Jain