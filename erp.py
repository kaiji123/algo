def implied_erp(forward_eps, current_price, long_term_growth, risk_free_rate):
    """
    Calculate the implied equity risk premium using the Earnings Yield Model.
    
    Parameters:
    - forward_eps: Forward earnings per share (e.g., from analyst estimates)
    - current_price: Current stock or index price
    - long_term_growth: Expected perpetual growth rate of earnings (as decimal)
    - risk_free_rate: Risk-free rate (e.g., 10-year Treasury yield, as decimal)
    
    Returns:
    - Implied Equity Risk Premium (as decimal)
    """
    earnings_yield = forward_eps / current_price
    implied_return = earnings_yield + long_term_growth
    implied_erp = implied_return - risk_free_rate
    return implied_erp
