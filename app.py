import streamlit as st
import yfinance as yf
import pandas as pd
from xgboost import XGBRegressor
import plotly.graph_objects as go

st.title("📈 AI Financial Predictor 2026")

ticker = st.text_input("Enter Stock Ticker (e.g., AAPL, NVDA)", "AAPL")
data = yf.download(ticker, period="2y")

# Feature Engineering
data['MA7'] = data['Close'].rolling(window=7).mean()
data['MA21'] = data['Close'].rolling(window=21).mean()
data = data.dropna()

# Simple Model Training
X = data[['MA7', 'MA21']]
y = data['Close']
model = XGBRegressor()
model.fit(X, y)

# Prediction for the next day
latest_features = data[['MA7', 'MA21']].iloc[[-1]]
prediction = model.predict(latest_features)

st.metric(label=f"Predicted Next Close ({ticker})", value=f"${prediction[0]:.2f}")

# Price chart with moving averages
fig = go.Figure()
fig.add_trace(go.Scatter(x=data.index, y=data['Close'], name='Close', line=dict(color='#1f77b4')))
fig.add_trace(go.Scatter(x=data.index, y=data['MA7'], name='MA 7', line=dict(color='orange', dash='dash')))
fig.add_trace(go.Scatter(x=data.index, y=data['MA21'], name='MA 21', line=dict(color='green', dash='dash')))
fig.update_layout(title=f"{ticker} Price & Moving Averages", xaxis_title="Date", yaxis_title="Price ($)", height=400)
st.plotly_chart(fig, use_container_width=True)
