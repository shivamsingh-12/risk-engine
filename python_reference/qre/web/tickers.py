"""Phase 24: names for the tickers the app knows, so the ticker box can search by company as well as by symbol.

Any other ticker still works with Yahoo Finance in the local app; it just has no name to show.
"""
NAMES = {
    "AAL": "American Airlines", "AAPL": "Apple", "AMZN": "Amazon", "BA": "Boeing", "BAC": "Bank of America",
    "CAT": "Caterpillar", "CCL": "Carnival (cruises)", "F": "Ford Motor", "GOOGL": "Alphabet (Google)",
    "GS": "Goldman Sachs", "INTC": "Intel", "JNJ": "Johnson & Johnson", "JPM": "JPMorgan Chase", "KO": "Coca-Cola",
    "M": "Macy's", "META": "Meta Platforms", "MSFT": "Microsoft", "NVDA": "NVIDIA", "PARA": "Paramount",
    "PG": "Procter & Gamble", "T": "AT&T", "TSLA": "Tesla", "VZ": "Verizon", "WBD": "Warner Bros. Discovery",
    "WMT": "Walmart", "XOM": "Exxon Mobil",
    "SPY": "S&P 500 index fund (SPDR ETF)", "QQQ": "Nasdaq-100 index fund (Invesco ETF)",
    "IWM": "US small companies: Russell 2000 fund (iShares ETF)",
    "EFA": "Developed markets outside the US (iShares ETF)", "EEM": "Emerging markets (iShares ETF)",
    "TLT": "Long-term US Treasury bonds, 20+ years (iShares ETF)",
    "IEF": "Medium-term US Treasury bonds, 7-10 years (iShares ETF)",
    "SHY": "Short-term US Treasury bonds, 1-3 years (iShares ETF)",
    "LQD": "Investment-grade corporate bonds (iShares ETF)", "HYG": "High-yield corporate bonds (iShares ETF)",
    "GLD": "Gold (SPDR Gold Shares)", "USO": "Crude oil (United States Oil Fund)",
    "VNQ": "US real estate, REITs (Vanguard ETF)",
    "XLK": "Technology sector (SPDR ETF)", "XLF": "Financial sector (SPDR ETF)", "XLE": "Energy sector (SPDR ETF)",
    "XLV": "Health care sector (SPDR ETF)", "XLY": "Consumer discretionary sector (SPDR ETF)",
    "XLP": "Consumer staples sector (SPDR ETF)", "XLI": "Industrial sector (SPDR ETF)",
    "XLU": "Utilities sector (SPDR ETF)", "XLB": "Materials sector (SPDR ETF)",
}


def listing(symbols):
    """[{symbol, name}] in the given order; name is "" for a symbol the app has no name for."""
    return [{"symbol": s, "name": NAMES.get(s, "")} for s in symbols]
