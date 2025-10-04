import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from ta.momentum import RSIIndicator
import yfinance as yf
import datetime

# === CONFIGURATION ===

CONFIG = {
    'us': {'tick_size': 0.03125, 'dollar_per_tick': 31.25, 'comms': 93.75},
    'nq': {'tick_size': 0.25,    'dollar_per_tick': 5.00,  'comms': 50},
    'lc': {'tick_size': 0.00025, 'dollar_per_tick': 10.00, 'comms': 30},
    'kc': {'tick_size': 0.05,    'dollar_per_tick': 18.75, 'comms': 60},
    'gc': {'tick_size': 0.10,    'dollar_per_tick': 10.00, 'comms': 30},
    'es': {'tick_size': 0.25,    'dollar_per_tick': 12.50, 'comms': 30},
    'cl': {'tick_size': 0.01,    'dollar_per_tick': 10.00, 'comms': 30},
}
DATA_DIR = '/home/flare9x/code_base/daily_trend_follow/data/'
SYMBOLS = ['kc', 'gc', 'cl', 'nq']

# === DATA LOADING & INDICATORS ===

def load_symbol(symbol: str, data_dir=DATA_DIR) -> pd.DataFrame:
    filepath = os.path.join(data_dir, f"{symbol}_day_24_hr.txt")
    df = pd.read_csv(
        filepath,
        sep=',',
        parse_dates=['Date'],
        index_col='Date',
        usecols=['Date', 'Open', 'High', 'Low', 'Close'],
        engine='python',
        quotechar='"'
    )
    return df.sort_index()

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df['ROC20'] = df['Close'].pct_change(30)
    tr = pd.concat([
        df['High'] - df['Low'],
        (df['High'] - df['Close'].shift()).abs(),
        (df['Low'] - df['Close'].shift()).abs()
    ], axis=1).max(axis=1)
    df['ATR14'] = tr.rolling(5).mean()
    return df

# === STRATEGY: 30-Day Momentum with Trailing Stop ===

def momentum_trailing_stop_strategy(data: dict, config: dict) -> pd.DataFrame:
    close_df = pd.DataFrame({s: df['Close'] for s, df in data.items()}).dropna()
    trades = []
    position = None

    for today in close_df.index:
        if position is None:
            roc_today = {
                s: df.loc[today, 'ROC20']
                for s, df in data.items()
                if today in df.index and not np.isnan(df.loc[today, 'ROC20'])
            }
            if not roc_today:
                continue
            pick = max(roc_today, key=roc_today.get)
            df = data[pick]
            entry_price = df.loc[today, 'Close']
            atr = df.loc[today, 'ATR14']
            trail_stop = entry_price - 2 * atr
            position = {
                'symbol': pick,
                'entry_date': today,
                'entry_price': entry_price,
                'trail_stop': trail_stop
            }
        else:
            s = position['symbol']
            df = data[s]
            if today not in df.index:
                continue
            price = df.loc[today, 'Close']
            atr = df.loc[today, 'ATR14']
            position['trail_stop'] = max(position['trail_stop'], price - 3 * atr)
            if price <= position['trail_stop']:
                exit_trade(trades, position, price, today, config[s])
                position = None

    # Force exit on final day
    if position:
        s = position['symbol']
        last_day = close_df.index[-1]
        final_price = data[s].loc[last_day, 'Close']
        exit_trade(trades, position, final_price, last_day, config[s])

    return pd.DataFrame(trades).sort_values('exit_date').set_index('exit_date')

def exit_trade(trades, position, exit_price, exit_date, cfg):
    ticks = (exit_price - position['entry_price']) / cfg['tick_size']
    pnl = ticks * cfg['dollar_per_tick'] - cfg['comms']
    ret = (exit_price / position['entry_price']) - 1
    trades.append({
        'symbol': position['symbol'],
        'entry_date': position['entry_date'],
        'entry_price': position['entry_price'],
        'exit_date': exit_date,
        'exit_price': exit_price,
        'return': ret,
        'pnl': pnl
    })

# === STRATEGY: Earnings RSI Backtest ===

def fetch_data(ticker, start_date):
    stock = yf.Ticker(ticker)
    df = stock.history(start=start_date)
    df = df[['Close']]
    df['RSI'] = RSIIndicator(df['Close'], window=14).rsi()
    return df

def simulate_earnings_dates(ticker):
    stock = yf.Ticker(ticker)
    earnings = stock.earnings_dates
    if earnings is None:
        return []
    return earnings.index.strftime('%Y-%m-%d').tolist()

def earnings_rsi_backtest(df, earnings_dates, hold_days=7):
    trades = []
    for date_str in earnings_dates:
        if date_str not in df.index:
            continue
        date = pd.to_datetime(date_str)
        entry_date = date + pd.Timedelta(days=1)
        if entry_date not in df.index:
            continue
        exit_date = entry_date + pd.Timedelta(days=hold_days)
        sub_df = df.loc[entry_date:exit_date]
        entry_price = df.loc[entry_date]['Close']
        exit_price = sub_df['Close'].iloc[-1] if len(sub_df) > 0 else entry_price
        rsi_exit = sub_df[sub_df['RSI'] > 70]
        if not rsi_exit.empty:
            exit_price = rsi_exit.iloc[0]['Close']
        pnl = (exit_price - entry_price) / entry_price
        trades.append({'entry': entry_date, 'exit': exit_date, 'pnl': pnl})
    return pd.DataFrame(trades)

# === STRATEGY: Intraday Fade ===

def fetch_intraday_data(ticker, start, end, interval):
    data = yf.download(ticker, start=start, end=end, interval=interval, progress=False)
    data.dropna(inplace=True)
    return data

def identify_fade_opportunities(data, threshold=0.001, hold_period=30):
    data['Date'] = data.index.date
    fade_signals = []
    for date in data['Date'].unique():
        day_data = data[data['Date'] == date]
        if len(day_data) < 60:
            continue
        open_price = day_data.iloc[0]['Open']
        for i in range(30):
            current_price = day_data.iloc[i]['Close']
            price_change = (current_price - open_price) / open_price
            if abs(price_change) >= threshold:
                signal = {
                    'Date': date,
                    'Time': day_data.index[i],
                    'Position': 'Short' if price_change > 0 else 'Long',
                    'Entry_Price': current_price,
                    'Exit_Time': day_data.index[i + hold_period] if i + hold_period < len(day_data) else day_data.index[-1],
                    'Exit_Price': day_data.iloc[i + hold_period]['Close'] if i + hold_period < len(day_data) else day_data.iloc[-1]['Close']
                }
                signal['PnL'] = (signal['Exit_Price'] - signal['Entry_Price']) if signal['Position'] == 'Long' else (signal['Entry_Price'] - signal['Exit_Price'])
                fade_signals.append(signal)
                break
    return pd.DataFrame(fade_signals)

# === PLOTTING & REPORTING ===

def plot_equity_curve(trades_df: pd.DataFrame, title='Cumulative P&L'):
    equity = trades_df['pnl'].cumsum()
    plt.figure(figsize=(12, 6))
    plt.step(equity.index, equity.values, where='post')
    plt.title(title)
    plt.xlabel('Date')
    plt.ylabel('Cumulative P&L (USD)')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def print_trade_stats(trades_df):
    print(trades_df)
    print("\nTotal Return:", (1 + trades_df['pnl']).prod() - 1)
    print("Average Trade Return:", trades_df['pnl'].mean())



def etf_arbitrage_signals(etf: str, components: list, period="5d", interval="1m", z_threshold=2, rolling_window=60):
    """
    Detects ETF arbitrage opportunities by comparing ETF price to synthetic NAV (equal-weight of components).
    
    Args:
        etf (str): Ticker of the ETF (e.g., "SPY").
        components (list): List of component tickers (subset or full basket).
        period (str): Download period (default "5d").
        interval (str): Data interval (default "1m").
        z_threshold (float): Z-score threshold for signal generation.
        rolling_window (int): Rolling window for z-score calculation.
        
    Returns:
        pd.DataFrame: DataFrame with ETF price, synthetic NAV, spread, z-score, and signals.
    """
    print(f"Downloading {etf} and components data...")
    etf_data = yf.download(etf, period=period, interval=interval)
    comp_data = {symbol: yf.download(symbol, period=period, interval=interval) for symbol in components}

    # Create aligned DataFrame
    df = pd.DataFrame(index=etf_data.index)
    df['ETF'] = etf_data['Close']

    for symbol, data in comp_data.items():
        df[symbol] = data['Close']
    
    df.dropna(inplace=True)  # Drop rows with missing data

    # Synthetic NAV (equal-weighted)
    df['synthetic_nav'] = df[components].mean(axis=1)

    # Spread and z-score
    df['spread'] = df['ETF'] - df['synthetic_nav']
    df['z_score'] = (df['spread'] - df['spread'].rolling(rolling_window).mean()) / df['spread'].rolling(rolling_window).std()

    # Entry/Exit signals
    df['long_signal'] = df['z_score'] < -z_threshold
    df['short_signal'] = df['z_score'] > z_threshold

    return df[['ETF', 'synthetic_nav', 'spread', 'z_score', 'long_signal', 'short_signal']]
# === MAIN SCRIPT EXAMPLES ===

if __name__ == "__main__":
    # Example 1: Momentum Trailing Stop
    data = {s: compute_indicators(load_symbol(s)) for s in SYMBOLS}
    trades_df = momentum_trailing_stop_strategy(data, CONFIG)
    plot_equity_curve(trades_df, title='Momentum Trailing Stop Strategy')
    print_trade_stats(trades_df)

    # Example 2: Earnings RSI
    TICKER = "AAPL"
    LOOKBACK_YEARS = 2
    start_date = (datetime.datetime.now() - datetime.timedelta(days=365*LOOKBACK_YEARS)).strftime('%Y-%m-%d')
    df = fetch_data(TICKER, start_date)
    earnings_dates = simulate_earnings_dates(TICKER)
    results = earnings_rsi_backtest(df, earnings_dates)
    print_trade_stats(results)

    # Example 3: Intraday Fade
    TICKER = "SPY"
    START_DATE = "2024-01-01"
    END_DATE = "2024-01-31"
    INTERVAL = "1m"
    intraday_data = fetch_intraday_data(TICKER, START_DATE, END_DATE, INTERVAL)
    fade_signals = identify_fade_opportunities(intraday_data)
    print(fade_signals)
