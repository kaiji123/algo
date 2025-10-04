import pandas as pd
import numpy as np

def compute_adx(data: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    Computes the Average Directional Index (ADX), Positive Directional Indicator (+DI), 
    and Negative Directional Indicator (-DI) from OHLC price data.
    
    Parameters:
        data (pd.DataFrame): DataFrame with columns ['High', 'Low', 'Close']
        period (int): Period over which to calculate the indicators (default is 14)

    Returns:
        pd.DataFrame: Original DataFrame with new columns ['+DI', '-DI', 'ADX']
    """

    high = data['High']
    low = data['Low']
    close = data['Close']

    # Calculate directional movements
    plus_dm = high.diff()
    minus_dm = low.diff()

    plus_dm = np.where((plus_dm > minus_dm) & (plus_dm > 0), plus_dm, 0)
    minus_dm = np.where((minus_dm > plus_dm) & (minus_dm > 0), minus_dm, 0)

    # True Range (TR)
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.DataFrame([tr1, tr2, tr3]).max(axis=0)

    # Smoothed TR, +DM, -DM
    atr = pd.Series(tr).rolling(window=period).sum()
    plus_di = 100 * pd.Series(plus_dm).rolling(window=period).sum() / atr
    minus_di = 100 * pd.Series(minus_dm).rolling(window=period).sum() / atr

    # DX and ADX
    dx = (abs(plus_di - minus_di) / (plus_di + minus_di)) * 100
    adx = dx.rolling(window=period).mean()

    # Append to DataFrame
    data = data.copy()
    data['+DI'] = plus_di
    data['-DI'] = minus_di
    data['ADX'] = adx

    return data


# Sample usage with OHLC data
import yfinance as yf

df = yf.download("AAPL", start="2022-01-01", end="2023-01-01")
adx_data = compute_adx(df[['High', 'Low', 'Close']], period=14)
print(adx_data[['+DI', '-DI', 'ADX']].tail())
