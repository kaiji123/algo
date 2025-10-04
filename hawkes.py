import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def simulate_hawkes(mu, alpha, beta, T, seed=None):
    """
    Simulate a univariate Hawkes process using Ogata's thinning method.

    Parameters:
    - mu: float, baseline intensity
    - alpha: float, excitation factor (how much one event increases future intensity)
    - beta: float, decay rate of the excitation (how quickly the effect fades)
    - T: float, time horizon
    - seed: int or None, random seed for reproducibility

    Returns:
    - events: list of event timestamps
    """

    if seed is not None:
        np.random.seed(seed)

    events = []
    t = 0
    lambda_t = mu  # start with baseline intensity

    while t < T:
        lambda_bar = lambda_t
        u = np.random.uniform()
        w = -np.log(u) / lambda_bar
        t = t + w

        # Update intensity with past events
        lambda_t = mu + np.sum(alpha * np.exp(-beta * (t - np.array(events))))
        
        d = np.random.uniform()
        if d <= lambda_t / lambda_bar:
            if t < T:
                events.append(t)

    return events
def hawkes_kernel(data: pd.Series, kappa: float) -> pd.Series:
    """
    Applies a Hawkes kernel to a time series (exponential decay of past influence).
    
    Parameters:
    - data: pd.Series of input events (e.g., trade sizes or 0/1 binary events)
    - kappa: decay rate (must be > 0)

    Returns:
    - pd.Series: filtered/intensity series with same index
    """
    assert kappa > 0.0, "kappa must be positive"
    
    alpha = np.exp(-kappa)
    arr = data.to_numpy()
    output = np.full(len(data), np.nan)

    for i in range(len(data)):
        if i == 0 or np.isnan(output[i - 1]):
            output[i] = arr[i]
        else:
            output[i] = output[i - 1] * alpha + arr[i]

    return pd.Series(output * kappa, index=data.index)
def vol_signal(close: pd.Series, vol_hawkes: pd.Series, lookback:int):
    signal = np.zeros(len(close))
    q05 = vol_hawkes.rolling(lookback).quantile(0.05)
    q95 = vol_hawkes.rolling(lookback).quantile(0.95)
    
    last_below = -1
    curr_sig = 0

    for i in range(len(signal)):
        if vol_hawkes.iloc[i] < q05.iloc[i]:
            last_below = i
            curr_sig = 0

        if vol_hawkes.iloc[i] > q95.iloc[i] \
           and vol_hawkes.iloc[i - 1] <= q95.iloc[i - 1] \
           and last_below > 0 :
            
            change = close.iloc[i] - close.iloc[last_below]
            if change > 0.0:
                curr_sig = 1
            else:
                curr_sig = -1
        signal[i] = curr_sig

    return signal

def get_trades_from_signal(data: pd.DataFrame, signal: np.array):
    # Gets trade entry and exit times from a signal
    # that has values of -1, 0, 1. Denoting short,flat,and long.
    # No position sizing.

    long_trades = []
    short_trades = []

    close_arr = data['close'].to_numpy()
    last_sig = 0.0
    open_trade = None
    idx = data.index
    for i in range(len(data)):
        if signal[i] == 1.0 and last_sig != 1.0: # Long entry
            if open_trade is not None:
                open_trade[2] = idx[i]
                open_trade[3] = close_arr[i]
                short_trades.append(open_trade)

            open_trade = [idx[i], close_arr[i], -1, np.nan]
        if signal[i] == -1.0  and last_sig != -1.0: # Short entry
            if open_trade is not None:
                open_trade[2] = idx[i]
                open_trade[3] = close_arr[i]
                long_trades.append(open_trade)

            open_trade = [idx[i], close_arr[i], -1, np.nan]
        
        if signal[i] == 0.0 and last_sig == -1.0: # Short exit
            open_trade[2] = idx[i]
            open_trade[3] = close_arr[i]
            short_trades.append(open_trade)
            open_trade = None

        if signal[i] == 0.0  and last_sig == 1.0: # Long exit
            open_trade[2] = idx[i]
            open_trade[3] = close_arr[i]
            long_trades.append(open_trade)
            open_trade = None

        last_sig = signal[i]

    long_trades = pd.DataFrame(long_trades, columns=['entry_time', 'entry_price', 'exit_time', 'exit_price'])
    short_trades = pd.DataFrame(short_trades, columns=['entry_time', 'entry_price', 'exit_time', 'exit_price'])

    long_trades['percent'] = (long_trades['exit_price'] - long_trades['entry_price']) / long_trades['entry_price']
    short_trades['percent'] = -1 * (short_trades['exit_price'] - short_trades['entry_price']) / short_trades['entry_price']
    long_trades = long_trades.set_index('entry_time')
    short_trades = short_trades.set_index('entry_time')
    return long_trades, short_trades

# Example usage
if __name__ == "__main__":
    mu = 0.2     # base intensity
    alpha = 0.5  # excitation
    beta = 1.0   # decay
    T = 100      # time horizon

    events = simulate_hawkes(mu, alpha, beta, T, seed=42)

    # Plot the events
    plt.figure(figsize=(10, 1))
    plt.eventplot(events, orientation='horizontal', colors='black')
    plt.title("Simulated Hawkes Process Events")
    plt.xlabel("Time")
    plt.show()
