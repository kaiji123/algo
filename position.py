import numpy as np

def kelly_criterion(expected_return, variance):
    """
    Calculate the Kelly Criterion for an asset.
    
    Parameters:
    - expected_return: The expected return of the asset (mean return)
    - variance: The variance of the asset return (or standard deviation squared)
    
    Returns:
    - Optimal fraction of capital to bet (Kelly fraction)
    """
    # Kelly criterion: f* = expected return / variance
    return expected_return / variance

def optimal_f(p, b):
    """
    Calculate the Optimal F (Fractional Kelly) for a bet or trade.
    
    Parameters:
    - p: Probability of winning (decimal)
    - b: Odds received on the bet (net profit per unit wagered)
    
    Returns:
    - Optimal fraction to bet (Optimal F)
    """
    # Optimal F: f* = (p * (b + 1) - 1) / b
    return (p * (b + 1) - 1) / b

# Example Usage:
# Kelly Criterion Example
expected_return = 0.08  # 8% expected return
variance = 0.04         # 4% variance in returns
kelly_f = kelly_criterion(expected_return, variance)
print(f"Kelly Fraction to bet: {kelly_f:.4f}")

# Optimal F Example
probability_of_winning = 0.6  # 60% chance of winning
odds = 1.5                    # 1.5x return on winning
optimal_f_value = optimal_f(probability_of_winning, odds)
print(f"Optimal F (Fractional Kelly) to bet: {optimal_f_value:.4f}")




def cppi_strategy(initial_value, floor_value, multiplier, returns, risk_free_rate=0.02):
    """
    Implement the CPPI strategy.
    
    Parameters:
    - initial_value: Initial portfolio value
    - floor_value: Floor value for the portfolio (minimum acceptable value)
    - multiplier: The multiplier used to calculate exposure to risky asset
    - returns: Array of returns of the risky asset (e.g., stock returns)
    - risk_free_rate: Risk-free rate (default is 0.02 for 2%)
    
    Returns:
    - portfolio_values: A list of portfolio values over time
    """
    portfolio_value = initial_value
    risky_assets_value = 0
    safe_assets_value = portfolio_value - risky_assets_value
    portfolio_values = [portfolio_value]
    
    for r in returns:
        # Calculate exposure to risky assets
        risky_assets_value = multiplier * (portfolio_value - floor_value)
        # If the portfolio value goes below the floor, only hold safe assets
        if portfolio_value <= floor_value:
            risky_assets_value = 0
        
        safe_assets_value = portfolio_value - risky_assets_value
        # Update portfolio value based on risky and safe assets returns
        portfolio_value = risky_assets_value * (1 + r) + safe_assets_value * (1 + risk_free_rate)
        portfolio_values.append(portfolio_value)
    
    return portfolio_values

# Simulate returns (risky asset)
np.random.seed(42)
returns = np.random.normal(0.05, 0.2, 100)  # Simulate 100 daily returns with mean=5%, std=20%

# Run CPPI Strategy
initial_value = 100000  # Initial portfolio value
floor_value = 90000     # Floor value (protecting from falling below this)
multiplier = 4          # Multiplier to control risky asset exposure

portfolio_values = cppi_strategy(initial_value, floor_value, multiplier, returns)

# Plot the portfolio value over time
plt.plot(portfolio_values)
plt.title("CPPI Strategy Portfolio Value")
plt.xlabel("Time")
plt.ylabel("Portfolio Value")
plt.show()