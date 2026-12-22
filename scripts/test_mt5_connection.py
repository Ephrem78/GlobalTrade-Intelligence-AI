
import MetaTrader5 as mt5

MT5_PATH = r"C:\Program Files\Vantage Markets MT5 Terminal\terminal64.exe"

if not mt5.initialize(path=MT5_PATH, timeout=60000):
    print("MT5 connection failed.")
    print("Error:", mt5.last_error())
    raise SystemExit(1)

account = mt5.account_info()

if account is None:
    print("Could not retrieve account information.")
    print("Error:", mt5.last_error())
    mt5.shutdown()
    raise SystemExit(1)

print("MT5 connection: SUCCESS")
print("Broker:", account.company)
print("Server:", account.server)
print("Account currency:", account.currency)
print("Account balance:", account.balance)

mt5.shutdown()
print("Python connection closed.")
