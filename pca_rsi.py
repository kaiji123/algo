import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import ta
import bt

# Step 1: Download price data
def get_data(ticker="AAPL", start="2020-01-01", end="2024-01-01"):
    df = yf.download(ticker, start=start, end=end)
    df = df[['Close']].rename(columns={'Close': 'close'})
    return df

# Step 2: Compute RSI over multiple windows
def compute_multi_rsi(df, windows=[7, 14, 21, 28]):
    for w in windows:
        df[f'rsi_{w}'] = ta.momentum.RSIIndicator(df['close'], window=w).rsi()
    return df.dropna()

# Step 3: Apply PCA to RSI features
def pca_on_rsi(df, n_components=2):
    rsi_cols = [col for col in df.columns if 'rsi_' in col]
    rsi_matrix = df[rsi_cols].values
    pca = PCA(n_components=n_components)
    pcs = pca.fit_transform(rsi_matrix)

    for i in range(n_components):
        df[f'pca_rsi_{i+1}'] = pcs[:, i]

    return df, pca

# Step 4: Create signal and backtest
def run_backtest(df):
    df['signal'] = 0
    df.loc[df['pca_rsi_1'] < 0, 'signal'] = 1
    df.loc[df['pca_rsi_1'] > 0, 'signal'] = 0

    df['signal'] = df['signal'].shift(1).fillna(0)  # avoid lookahead bias
    prices = df['close']
    signal = df['signal']

    strategy = bt.Strategy('PCA-RSI',
        [bt.algos.RunDaily(),
         bt.algos.SelectAll(),
         bt.algos.WeighTarget(signal),
         bt.algos.Rebalance()]
    )

    portfolio = bt.Backtest(strategy, prices)
    return bt.run(portfolio)

# Run the full pipeline
df = get_data("AAPL", start="2020-01-01", end="2024-01-01")
df = compute_multi_rsi(df)
df, pca_model = pca_on_rsi(df)
results = run_backtest(df)

# Show results
results.display()
results.plot()
