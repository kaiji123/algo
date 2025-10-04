import yfinance as yf

ticker = yf.Ticker("AAPL")

# Get all expiry dates
expirations = ticker.options
print("Available Expiries:", expirations)

# Get option chain for a specific date
date = expirations[0]
opt_chain = ticker.option_chain(date)

# Calls and puts are DataFrames
calls = opt_chain.calls
puts = opt_chain.puts

print("Calls:\n", calls.head())
print("Puts:\n", puts.head())
