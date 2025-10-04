import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

# ---- Configuration ----
symbol = "AAPL"
buffer_days = 5  # minimum days before and after earnings

# ---- Step 1: Load ticker and earnings ----
ticker = yf.Ticker(symbol)
earnings_calendar = ticker.calendar

if 'Earnings Date' not in earnings_calendar.index:
    raise ValueError("No earnings date found.")

earnings_date = pd.to_datetime(earnings_calendar.loc['Earnings Date'][0])
print(f"Earnings date: {earnings_date.date()}")

# ---- Step 2: Get option expiration dates ----
expiries = [pd.to_datetime(e) for e in ticker.options]

# Filter expiries: front before earnings, back after
today = datetime.today()

front_expiry = next((e for e in expiries if today < e < earnings_date - timedelta(days=buffer_days)), None)
back_expiry = next((e for e in expiries if e > earnings_date + timedelta(days=buffer_days)), None)

if not front_expiry or not back_expiry:
    raise ValueError("Could not find suitable front/back expiries around earnings.")

print(f"Front Expiry: {front_expiry.date()}, Back Expiry: {back_expiry.date()}")

# ---- Step 3: Choose ATM strike ----
spot_price = ticker.history(period="1d")['Close'].iloc[-1]
atm_strike = round(spot_price / 5) * 5  # Nearest strike multiple of 5
print(f"Spot price: {spot_price:.2f}, ATM Strike: {atm_strike}")

# ---- Step 4: Load option chains ----
front_chain = ticker.option_chain(front_expiry.strftime("%Y-%m-%d")).calls
back_chain = ticker.option_chain(back_expiry.strftime("%Y-%m-%d")).calls

front_call = front_chain[front_chain['strike'] == atm_strike]
back_call = back_chain[back_chain['strike'] == atm_strike]

if front_call.empty or back_call.empty:
    raise ValueError("Strike not found in one of the chains.")

# ---- Step 5: Calculate Calendar Spread ----
def mid_price(row):
    return (row['bid'] + row['ask']) / 2

front_mid = mid_price(front_call.iloc[0])
back_mid = mid_price(back_call.iloc[0])

debit = back_mid - front_mid

print("\n--- Calendar Spread Summary ---")
print(f"Sell front-month call @ {front_mid:.2f}")
print(f"Buy back-month call @ {back_mid:.2f}")
print(f"Net Debit (Cost): ${debit:.2f}")

# Optional: Save to file
# pd.DataFrame({"front_call": [front_call.iloc[0].to_dict()],
#               "back_call": [back_call.iloc[0].to_dict()]}).to_json("calendar_spread.json")

