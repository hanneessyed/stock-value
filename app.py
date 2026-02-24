from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

app = Flask(__name__)
CORS(app)

# ─────────────────────────────────────────────
# Helper: compute RSI
# ─────────────────────────────────────────────
def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


# ─────────────────────────────────────────────
# 1. Company Information Endpoint
# GET /api/company/<symbol>
# ─────────────────────────────────────────────
@app.route("/api/company/<symbol>", methods=["GET"])
def company_info(symbol):
    try:
        ticker = yf.Ticker(symbol.upper())
        info = ticker.info

        if not info or info.get("regularMarketPrice") is None and info.get("currentPrice") is None:
            # try a quick check
            pass

        officers = []
        for officer in info.get("companyOfficers", []):
            officers.append({
                "name": officer.get("name", "N/A"),
                "title": officer.get("title", "N/A"),
                "age": officer.get("age", "N/A"),
                "totalPay": officer.get("totalPay", "N/A"),
            })

        data = {
            "symbol": symbol.upper(),
            "longName": info.get("longName", "N/A"),
            "shortName": info.get("shortName", "N/A"),
            "industry": info.get("industry", "N/A"),
            "sector": info.get("sector", "N/A"),
            "country": info.get("country", "N/A"),
            "city": info.get("city", "N/A"),
            "website": info.get("website", "N/A"),
            "fullTimeEmployees": info.get("fullTimeEmployees", "N/A"),
            "businessSummary": info.get("longBusinessSummary", "N/A"),
            "marketCap": info.get("marketCap", "N/A"),
            "currency": info.get("currency", "USD"),
            "exchange": info.get("exchange", "N/A"),
            "officers": officers,
        }
        return jsonify({"success": True, "data": data})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─────────────────────────────────────────────
# 2. Real-Time Stock Market Data Endpoint
# GET /api/stock/<symbol>
# ─────────────────────────────────────────────
@app.route("/api/stock/<symbol>", methods=["GET"])
def stock_data(symbol):
    try:
        ticker = yf.Ticker(symbol.upper())
        info = ticker.info

        current_price = (
            info.get("currentPrice")
            or info.get("regularMarketPrice")
            or info.get("previousClose")
        )
        prev_close = info.get("previousClose") or info.get("regularMarketPreviousClose")
        price_change = None
        pct_change = None
        if current_price and prev_close:
            price_change = round(current_price - prev_close, 4)
            pct_change = round((price_change / prev_close) * 100, 2)

        data = {
            "symbol": symbol.upper(),
            "marketState": info.get("marketState", "N/A"),
            "currency": info.get("currency", "USD"),
            "currentPrice": current_price,
            "previousClose": prev_close,
            "priceChange": price_change,
            "percentChange": pct_change,
            "open": info.get("open") or info.get("regularMarketOpen"),
            "dayHigh": info.get("dayHigh") or info.get("regularMarketDayHigh"),
            "dayLow": info.get("dayLow") or info.get("regularMarketDayLow"),
            "volume": info.get("volume") or info.get("regularMarketVolume"),
            "avgVolume": info.get("averageVolume"),
            "marketCap": info.get("marketCap"),
            "peRatio": info.get("trailingPE"),
            "eps": info.get("trailingEps"),
            "dividendYield": info.get("dividendYield"),
            "fiftyTwoWeekHigh": info.get("fiftyTwoWeekHigh"),
            "fiftyTwoWeekLow": info.get("fiftyTwoWeekLow"),
            "fiftyDayAverage": info.get("fiftyDayAverage"),
            "twoHundredDayAverage": info.get("twoHundredDayAverage"),
            "beta": info.get("beta"),
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
        return jsonify({"success": True, "data": data})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─────────────────────────────────────────────
# 3. Historical Market Data Endpoint
# POST /api/history/<symbol>
# Body: { "start": "YYYY-MM-DD", "end": "YYYY-MM-DD", "interval": "1d" }
# ─────────────────────────────────────────────
@app.route("/api/history/<symbol>", methods=["POST"])
def historical_data(symbol):
    try:
        payload = request.get_json(force=True) or {}
        start = payload.get("start")
        end = payload.get("end")
        interval = payload.get("interval", "1d")

        if not start or not end:
            return jsonify({"success": False, "error": "start and end dates are required"}), 400

        ticker = yf.Ticker(symbol.upper())
        df = ticker.history(start=start, end=end, interval=interval)

        if df.empty:
            return jsonify({"success": False, "error": "No data found for given range"}), 404

        df = df.reset_index()
        # Rename date column (can be 'Date' or 'Datetime')
        date_col = "Date" if "Date" in df.columns else "Datetime"
        df[date_col] = df[date_col].astype(str).str[:10]

        records = []
        for _, row in df.iterrows():
            records.append({
                "date": row[date_col],
                "open": round(float(row["Open"]), 4) if pd.notna(row["Open"]) else None,
                "high": round(float(row["High"]), 4) if pd.notna(row["High"]) else None,
                "low": round(float(row["Low"]), 4) if pd.notna(row["Low"]) else None,
                "close": round(float(row["Close"]), 4) if pd.notna(row["Close"]) else None,
                "volume": int(row["Volume"]) if pd.notna(row["Volume"]) else None,
            })

        return jsonify({
            "success": True,
            "symbol": symbol.upper(),
            "start": start,
            "end": end,
            "interval": interval,
            "count": len(records),
            "data": records,
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─────────────────────────────────────────────
# 4. Analytical Insights Endpoint
# GET /api/insights/<symbol>
# ─────────────────────────────────────────────
@app.route("/api/insights/<symbol>", methods=["GET"])
def analytical_insights(symbol):
    try:
        ticker = yf.Ticker(symbol.upper())
        end_date = datetime.today()
        start_date = end_date - timedelta(days=365)

        df = ticker.history(start=start_date.strftime("%Y-%m-%d"),
                            end=end_date.strftime("%Y-%m-%d"),
                            interval="1d")

        if df.empty or len(df) < 14:
            return jsonify({"success": False, "error": "Not enough historical data for analysis"}), 404

        close = df["Close"]

        # Moving Averages
        ma_50  = float(close.rolling(50).mean().iloc[-1])  if len(close) >= 50  else None
        ma_200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None

        # RSI (14)
        rsi_series = compute_rsi(close, 14)
        rsi = float(rsi_series.iloc[-1]) if not rsi_series.empty else None

        # Volatility (annualised std of daily returns)
        daily_returns = close.pct_change().dropna()
        volatility = float(daily_returns.std() * np.sqrt(252) * 100)  # as %

        # Trend (50-day slope direction)
        last_price = float(close.iloc[-1])
        trend = "Uptrend" if (ma_50 and last_price > ma_50) else "Downtrend"

        # Support / Resistance (52-week)
        support    = float(close.min())
        resistance = float(close.max())

        # Average volume (last 30 days)
        avg_volume_30 = float(df["Volume"].iloc[-30:].mean())

        # Momentum: 1-month return
        one_month_return = float((close.iloc[-1] / close.iloc[-22] - 1) * 100) if len(close) >= 22 else None

        # Recommendation logic
        if rsi is not None:
            if rsi < 30 and trend == "Uptrend":
                recommendation = "Strong Buy"
                rec_color = "green"
            elif rsi < 45:
                recommendation = "Buy"
                rec_color = "lightgreen"
            elif rsi > 70 and trend == "Downtrend":
                recommendation = "Strong Sell"
                rec_color = "red"
            elif rsi > 60:
                recommendation = "Sell"
                rec_color = "orange"
            else:
                recommendation = "Hold"
                rec_color = "yellow"
        else:
            recommendation = "Insufficient Data"
            rec_color = "gray"

        # Recent price history (last 90 days for chart)
        recent = df.tail(90).reset_index()
        date_col = "Date" if "Date" in recent.columns else "Datetime"
        recent[date_col] = recent[date_col].astype(str).str[:10]
        price_history = [
            {"date": row[date_col], "close": round(float(row["Close"]), 4)}
            for _, row in recent.iterrows()
        ]

        data = {
            "symbol": symbol.upper(),
            "lastPrice": round(last_price, 4),
            "ma50": round(ma_50, 4) if ma_50 else None,
            "ma200": round(ma_200, 4) if ma_200 else None,
            "rsi14": round(rsi, 2) if rsi else None,
            "volatility": round(volatility, 2),
            "trend": trend,
            "support": round(support, 4),
            "resistance": round(resistance, 4),
            "avgVolume30d": int(avg_volume_30),
            "oneMonthReturn": round(one_month_return, 2) if one_month_return else None,
            "recommendation": recommendation,
            "recommendationColor": rec_color,
            "priceHistory": price_history,
            "analysisDate": datetime.utcnow().strftime("%Y-%m-%d"),
        }
        return jsonify({"success": True, "data": data})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─────────────────────────────────────────────
# 5. Daily Market Updates (Sidebar)
# GET /api/market-updates
# ─────────────────────────────────────────────
MARKET_SYMBOLS = {
    "S&P 500":   "^GSPC",
    "NASDAQ":    "^IXIC",
    "Dow Jones": "^DJI",
    "Nifty 50":  "^NSEI",
    "Sensex":    "^BSESN",
    "FTSE 100":  "^FTSE",
    "Nikkei 225":"^N225",
    "Gold":      "GC=F",
    "Crude Oil": "CL=F",
    "Bitcoin":   "BTC-USD",
    "Apple":     "AAPL",
    "Tesla":     "TSLA",
    "Microsoft": "MSFT",
    "Google":    "GOOGL",
    "Amazon":    "AMZN",
}

@app.route("/api/market-updates", methods=["GET"])
def market_updates():
    try:
        results = []
        for name, sym in MARKET_SYMBOLS.items():
            try:
                t = yf.Ticker(sym)
                info = t.info
                price = (
                    info.get("currentPrice")
                    or info.get("regularMarketPrice")
                    or info.get("previousClose")
                )
                prev = info.get("previousClose") or info.get("regularMarketPreviousClose")
                change = round(price - prev, 4) if price and prev else None
                pct = round((change / prev) * 100, 2) if change and prev else None
                results.append({
                    "name": name,
                    "symbol": sym,
                    "price": price,
                    "change": change,
                    "percentChange": pct,
                    "currency": info.get("currency", "USD"),
                })
            except Exception:
                results.append({"name": name, "symbol": sym, "price": None, "change": None, "percentChange": None})
        return jsonify({"success": True, "data": results, "timestamp": datetime.utcnow().isoformat() + "Z"})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


# ─────────────────────────────────────────────
# Serve Frontend
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True, port=5000)
