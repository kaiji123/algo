import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Step 1: Simulate synthetic price data for currency pairs
np.random.seed(42)
dates = pd.date_range(start='2020-01-01', periods=500, freq='D')

pairs = {
    'EURUSD': np.cumsum(np.random.normal(0, 0.5, size=500)) + 100,
    'GBPUSD': np.cumsum(np.random.normal(0, 0.5, size=500)) + 101,
    'USDJPY': np.cumsum(np.random.normal(0, 0.5, size=500)) + 99,
    'AUDUSD': np.cumsum(np.random.normal(0, 0.5, size=500)) + 102,
    'USDCAD': np.cumsum(np.random.normal(0, 0.5, size=500)) + 98,
    'NZDUSD': np.cumsum(np.random.normal(0, 0.5, size=500)) + 100.5,
    'USDILS': np.cumsum(np.random.normal(0, 0.5, size=500)) + 97,  # Low volume example
}

# Simulated spreads for each pair (lower is better)
simulated_spreads = {
    'EURUSD': 0.1,
    'GBPUSD': 0.2,
    'USDJPY': 0.3,
    'AUDUSD': 0.2,
    'USDCAD': 0.15,
    'NZDUSD': 0.2,
    'USDILS': 0.7,  # High spread, should be filtered out
}

data = pd.DataFrame(pairs, index=dates)
returns = data.pct_change().dropna()

# Step 2: Build correlation matrix
correlation_matrix = returns.corr()

# Step 3: Find pair with highest correlation & acceptable spread
def get_best_pair(corr_matrix, spreads, min_corr=0.8, max_spread=0.3):
    best_pair = None
    best_corr = 0
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            pair1, pair2 = corr_matrix.columns[i], corr_matrix.columns[j]
            corr = corr_matrix.loc[pair1, pair2]
            spread_ok = spreads[pair1] < max_spread and spreads[pair2] < max_spread
            if corr > min_corr and corr > best_corr and spread_ok:
                best_pair = (pair1, pair2)
                best_corr = corr
    return best_pair, best_corr

(best_pair, corr_val) = get_best_pair(correlation_matrix, simulated_spreads)

if best_pair:
    pair_1, pair_2 = best_pair
    print(f"Selected pair: {pair_1} and {pair_2} with correlation {corr_val:.2f}")

    # Step 4: Calculate spread and mean reversion logic
    data['Spread'] = data[pair_1] - data[pair_2]
    window = 20
    data['Spread_MA'] = data['Spread'].rolling(window=window).mean()
    data['Spread_STD'] = data['Spread'].rolling(window=window).std()

    entry_threshold = 1.0
    exit_threshold = 0.0

    data['Long_Signal'] = data['Spread'] < data['Spread_MA'] - entry_threshold * data['Spread_STD']
    data['Short_Signal'] = data['Spread'] > data['Spread_MA'] + entry_threshold * data['Spread_STD']
    data['Exit_Signal'] = abs(data['Spread'] - data['Spread_MA']) < exit_threshold * data['Spread_STD']

    # Step 5: Generate trading positions
    position = 0
    positions = []
    for i in range(len(data)):
        if data['Long_Signal'].iloc[i]:
            position = 1  # Long pair_1, Short pair_2
        elif data['Short_Signal'].iloc[i]:
            position = -1  # Short pair_1, Long pair_2
        elif data['Exit_Signal'].iloc[i]:
            position = 0
        positions.append(position)
    data['Position'] = positions

    # Step 6: Strategy Returns
    data[f'{pair_1}_Return'] = data[pair_1].pct_change()
    data[f'{pair_2}_Return'] = data[pair_2].pct_change()
    data['Strategy_Return'] = data['Position'].shift(1) * (data[f'{pair_1}_Return'] - data[f'{pair_2}_Return'])
    data['Cumulative_Strategy_Return'] = (1 + data['Strategy_Return'].fillna(0)).cumprod()

    # Step 7: Plot
    plt.figure(figsize=(12, 6))
    plt.plot(data['Cumulative_Strategy_Return'], label='Mean Reversion Strategy')
    plt.title(f'Cumulative Return for {pair_1}/{pair_2} Strategy')
    plt.xlabel('Date')
    plt.ylabel('Cumulative Return')
    plt.grid(True)
    plt.legend()
    plt.show()
else:
    print("No suitable pair found based on correlation and spread thresholds.")
