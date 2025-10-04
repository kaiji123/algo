import numpy as np
import pandas as pd
import statsmodels.api as sm
import yfinance as yf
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


def ar_p_model(data, p, forecast_period=1):
    """
    Fit an AR(p) model and forecast future values.

    :param data: Time series data (e.g., stock prices or returns).
    :param p: Order of the AR model (number of lags).
    :param forecast_period: Number of periods to forecast.
    :return: Forecasted values and AR(p) coefficients.
    """
    # Create lagged versions of the data
    df = pd.DataFrame(data, columns=["Price"])
    for i in range(1, p+1):
        df[f'Lag_{i}'] = df['Price'].shift(i)

    df.dropna(inplace=True)

    # Prepare the features (X) and target (y)
    X = df[[f'Lag_{i}' for i in range(1, p+1)]]
    X = sm.add_constant(X)  # Add a constant for the intercept
    y = df['Price']

    # Fit the AR(p) model
    model = sm.OLS(y, X)
    results = model.fit()

    # Get the AR(p) coefficients
    ar_coeffs = results.params[1:]  # AR coefficients (excluding constant)

    # Forecast the next values
    last_values = df.iloc[-1, 1:].values  # Most recent p lagged values
    forecast = results.params[0] + np.dot(last_values, ar_coeffs)  # AR(p) formula

    # Forecast future values
    forecasts = [forecast]
    for _ in range(forecast_period - 1):
        forecast = results.params[0] + np.dot(forecasts[-1], ar_coeffs)
        forecasts.append(forecast)

    return forecasts, ar_coeffs

# Example usage with stock price data (using yfinance for AAPL stock)
ticker = 'AAPL'
data = yf.download(ticker, start="2020-01-01", end="2021-01-01")['Adj Close']  # Get adjusted close prices

# Forecast 5 periods (e.g., next 5 days of price)
forecast_period = 5
ar_p_forecast, ar_p_coeffs = ar_p_model(data, p=3, forecast_period=forecast_period)

print(f"AR(3) Coefficients: {ar_p_coeffs}")
print(f"Forecasted Prices for next {forecast_period} periods: {ar_p_forecast}")

def ma_q_model(data, q, forecast_period=1):
    """
    Fit an MA(q) model and forecast future values.

    :param data: Time series data (e.g., stock prices or returns).
    :param q: Order of the MA model (number of error lags).
    :param forecast_period: Number of periods to forecast.
    :return: Forecasted values and MA(q) coefficients.
    """
    # Calculate the error term (difference between the actual value and the mean)
    errors = data - np.mean(data)

    # Create lagged error terms
    df = pd.DataFrame(errors, columns=["Error"])
    for i in range(1, q+1):
        df[f'Error_Lag_{i}'] = df['Error'].shift(i)

    df.dropna(inplace=True)

    # Prepare the features (X) and target (y)
    X = df[[f'Error_Lag_{i}' for i in range(1, q+1)]]
    X = sm.add_constant(X)  # Add a constant for the intercept
    y = df['Error']

    # Fit the MA(q) model
    model = sm.OLS(y, X)
    results = model.fit()

    # Get the MA(q) coefficients
    ma_coeffs = results.params[1:]  # MA coefficients (excluding constant)

    # Forecast the next error term
    last_errors = df.iloc[-1, 1:].values  # Most recent q lagged error values
    forecast_error = np.dot(last_errors, ma_coeffs)  # MA(q) formula

    # Forecast future values (adding forecasted error to mean)
    forecasted_values = []
    for _ in range(forecast_period):
        forecast_value = np.mean(data) + forecast_error
        forecasted_values.append(forecast_value)

    return forecasted_values, ma_coeffs

# Example usage with stock price data
ma_q_forecast, ma_q_coeffs = ma_q_model(data, q=3, forecast_period=forecast_period)

print(f"MA(3) Coefficients: {ma_q_coeffs}")
print(f"Forecasted Prices for next {forecast_period} periods: {ma_q_forecast}")


def arma_pq_model(data, p, q, forecast_period=1):
    """
    Fit an ARMA(p, q) model and forecast future values.

    :param data: Time series data (e.g., stock prices or returns).
    :param p: Order of the AR model (number of lags).
    :param q: Order of the MA model (number of error lags).
    :param forecast_period: Number of periods to forecast.
    :return: Forecasted values and ARMA(p, q) coefficients.
    """
    # Fit AR(p) model
    ar_forecasts, ar_coeffs = ar_p_model(data, p, forecast_period)

    # Fit MA(q) model
    ma_forecasts, ma_coeffs = ma_q_model(data, q, forecast_period)

    # Combine AR and MA forecasts
    combined_forecasts = np.mean([ar_forecasts, ma_forecasts], axis=0)

    return combined_forecasts, ar_coeffs, ma_coeffs

# Example usage with stock price data
arma_forecast, arma_ar_coeffs, arma_ma_coeffs = arma_pq_model(data, p=3, q=3, forecast_period=forecast_period)

print(f"ARMA(3, 3) AR Coefficients: {arma_ar_coeffs}")
print(f"ARMA(3, 3) MA Coefficients: {arma_ma_coeffs}")
print(f"Forecasted Prices for next {forecast_period} periods: {arma_forecast}")
