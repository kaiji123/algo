from numpy import log, polyfit, sqrt, std, subtract
import pandas as pd
import statsmodels.api as sm
import yfinance as yf

def hurst(ts):
    lags = range(2, 100)
    tau = [sqrt(std(subtract(ts[lag:], ts[:-lag]))) for lag in lags]
    return polyfit(log(lags), log(tau), 1)[0]

def ar1_model(data, forecast_period=1):
    """
    Fit an AR(1) model and forecast future values.

    :param data: List or array of time series data (e.g., stock prices or returns).
    :param forecast_period: Number of periods to forecast.
    :return: Forecasted values and the AR(1) coefficient.
    """
    # Convert data to a pandas DataFrame for better handling
    df = pd.DataFrame(data, columns=["Price"])

    # Create lagged version of the data
    df['Lagged'] = df['Price'].shift(1)

    # Drop the first row (NaN values after shifting)
    df.dropna(inplace=True)

    # Fit the AR(1) model using Ordinary Least Squares (OLS)
    X = sm.add_constant(df['Lagged'])  # Add a constant for the intercept
    y = df['Price']

    model = sm.OLS(y, X)
    results = model.fit()

    # Get the AR(1) coefficient (phi_1) and intercept (constant)
    phi_1 = results.params[1]  # AR(1) coefficient
    intercept = results.params[0]  # Intercept

    # Forecast the next value using AR(1) formula
    last_value = df['Price'].iloc[-1]  # Get the most recent value
    forecast = intercept + phi_1 * last_value  # Apply AR(1) model

    # Forecast future values for the given forecast_period
    forecasts = [forecast]
    for _ in range(forecast_period - 1):
        forecast = intercept + phi_1 * forecasts[-1]
        forecasts.append(forecast)

    return forecasts, phi_1


# Example usage with stock price data (using yfinance for AAPL stock)
ticker = 'AAPL'
data = yf.download(ticker, start="2020-01-01", end="2021-01-01")['Adj Close']  # Get adjusted close prices

# Forecast 5 periods (e.g., next 5 days of price)
forecast_period = 5
forecasted_prices, ar1_coefficient = ar1_model(data, forecast_period)

print(f"AR(1) Coefficient: {ar1_coefficient:.4f}")
print(f"Forecasted Prices for next {forecast_period} periods: {forecasted_prices}")