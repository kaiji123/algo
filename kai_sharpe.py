import numpy as np


def calculate_sharpe_ratio(returns, risk_free_rate=0.0):
    """
    Calculate the Sharpe Ratio for a series of returns.
    
    :param returns: List or array of returns.
    :param risk_free_rate: The risk-free rate, default is 0.0 (can be adjusted for your scenario).
    :return: Sharpe ratio (float).
    """
    returns = np.array(returns)
    mean_return = np.mean(returns)
    std_return = np.std(returns)

    # Avoid division by zero
    if std_return == 0:
        return 0

    # Calculate the Sharpe ratio
    sharpe_ratio = (mean_return - risk_free_rate) / std_return
    return sharpe_ratio

# Example usage
returns = [0.1, 0.2, -0.05, 0.15, 0.1]  # Example returns (can be profit/debit or percentage returns)
risk_free_rate = 0.0  # Risk-free rate (e.g., 0 for simplicity)

sharpe_ratio = calculate_sharpe_ratio(returns, risk_free_rate)
print(f"Sharpe Ratio: {sharpe_ratio:.2f}")


def calculate_t_stat(returns, population_mean=0.0):
    """
    Calculate the t-statistic for a series of returns.
    
    :param returns: List or array of returns.
    :param population_mean: The population mean, often 0 in the context of financial returns.
    :return: t-statistic (float).
    """
    returns = np.array(returns)
    sample_mean = np.mean(returns)
    sample_std = np.std(returns, ddof=1)  # Use sample standard deviation
    n = len(returns)
    
    # Avoid division by zero
    if sample_std == 0 or n <= 1:
        return np.nan  # Return NaN if there are not enough data points or if std is zero
    
    # Calculate the t-statistic
    t_stat = (sample_mean - population_mean) / (sample_std / np.sqrt(n))
    return t_stat

# Example usage
returns = [0.1, 0.2, -0.05, 0.15, 0.1]  # Example returns
population_mean = 0.0  # Hypothesized mean (0 for no excess return)

t_stat = calculate_t_stat(returns, population_mean)
print(f"T-statistic: {t_stat:.2f}")