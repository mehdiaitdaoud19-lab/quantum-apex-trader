import ccxt
import pandas as pd
import numpy as np
import ta
import requests

def get_exchange():
    for ex_id, opts in [("bybit", {"defaultType": "linear"}), ("okx", {"defaultType": "swap"})]:
        try:
            ex = getattr(ccxt, ex_id)({"options": opts, "enableRateLimit": True})
            ex.fetch_ticker("BTC/USDT")
            return ex
        except Exception:
            continue
    return ccxt.binance({"options": {"defaultType": "future"}})

exchange = get_exchange()

def get_market_sentiment():
    try:
        url = "https://" + "api.alternative.me" + "/fng/"
        r = requests.get(url, timeout=5).json()
        data = r["data"][0]
        return {"fear_greed_index": int(data["value"]), "sentiment_label": data["value_classification"]}
    except Exception:
        return {"fear_greed_index": 50, "sentiment_label": "Neutral"}

def get_btc_regime():
    bars_4h = exchange.fetch_ohlcv("BTC/USDT", timeframe="4h", limit=210)
    df_4h = pd.DataFrame(bars_4h, columns=["ts", "open", "high", "low", "close", "volume"])
    ema200 = ta.trend.EMAIndicator(df_4h["close"], window=200).ema_indicator().iloc[-1]
    ema50 = ta.trend.EMAIndicator(df_4h["close"], window=50).ema_indicator().iloc[-1]
    price = float(df_4h["close"].iloc[-1])

    bars_15m = exchange.fetch_ohlcv("BTC/USDT", timeframe="15m", limit=80)
    df_15m = pd.DataFrame(bars_15m, columns=["ts", "open", "high", "low", "close", "volume"])

    regime = "BULLISH" if (price > ema200 and ema50 > ema200) else ("BEARISH" if price < ema200 else "CHOPPY")
    return {
        "btc_price": round(price, 1),
        "btc_regime_4h": regime,
        "btc_returns_15m": df_15m["close"].pct_change().dropna()
    }

def detect_smart_money_features(df: pd.DataFrame):
    typical_price = (df["high"] + df["low"] + df["close"]) / 3
    vwap = (typical_price * df["volume"]).tail(30).sum() / df["volume"].tail(30).sum()
    curr_price = float(df["close"].iloc[-1])
    vwap_pos = "فوق VWAP (قوة شرائية)" if curr_price > vwap else "تحت VWAP (ضغط بيعي)"

    fvg = "لا توجد فجوة قريبة"
    for i in range(len(df) - 4, len(df) - 1):
        if df["low"].iloc[i+1] > df["high"].iloc[i-1]:
            fvg = f"فجوة شرائية Bullish FVG عند {round(float(df['high'].iloc[i-1]), 5)}"
        elif df["high"].iloc[i+1] < df["low"].iloc[i-1]:
            fvg = f"فجوة بيعية Bearish FVG عند {round(float(df['low'].iloc[i-1]), 5)}"

    return round(float(vwap), 6), vwap_pos, fvg

def analyze_asset_quant(symbol: str, btc_returns: pd.Series):
    bars_4h = exchange.fetch_ohlcv(symbol, timeframe="4h", limit=210)
    df_4h = pd.DataFrame(bars_4h, columns=["ts", "open", "high", "low", "close", "volume"])
    ema200_4h = ta.trend.EMAIndicator(df_4h["close"], window=200).ema_indicator().iloc[-1]
    trend_4h = "BULLISH" if df_4h["close"].iloc[-1] > ema200_4h else "BEARISH"

    bars_15m = exchange.fetch_ohlcv(symbol, timeframe="15m", limit=80)
    df = pd.DataFrame(bars_15m, columns=["ts", "open", "high", "low", "close", "volume"])

    df["rsi"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi()
    df["adx"] = ta.trend.ADXIndicator(df["high"], df["low"], df["close"], window=14).adx()
    df["atr"] = ta.volatility.AverageTrueRange(df["high"], df["low"], df["close"], window=14).average_true_range()
    df["ema20"] = ta.trend.EMAIndicator(df["close"], window=20).ema_indicator()

    vwap_val, vwap_status, fvg_status = detect_smart_money_features(df)

    mean20, std20 = df["close"].tail(20).mean(), df["close"].tail(20).std()
    z_score = round(float((df["close"].iloc[-1] - mean20) / std20), 2) if std20 > 0 else 0.0
    rvol = round(float(df["volume"].iloc[-1] / df["volume"].tail(20).mean()), 2)

    try:
        funding = round(float(exchange.fetch_funding_rate(symbol).get("fundingRate", 0)) * 100, 4)
    except Exception:
        funding = 0.0

    last = df.iloc[-1]
    curr_price = float(last["close"])
    ema20_val = float(last["ema20"])
    adx_val = float(last["adx"])
    rsi_val = float(last["rsi"])

    # التحقق الصارم من توافق الاتجاه مع VWAP و EMA20 (منع التناقض)
    aligned_bearish = (trend_4h == "BEARISH" and curr_price < vwap_val and curr_price < ema20_val and 32 <= rsi_val <= 55)
    aligned_bullish = (trend_4h == "BULLISH" and curr_price > vwap_val and curr_price > ema20_val and 45 <= rsi_val <= 68)

    quant_score = 0
    if aligned_bearish or aligned_bullish:
        if adx_val >= 25: quant_score += 30
        elif adx_val >= 22: quant_score += 15
        if rvol >= 1.4: quant_score += 25
        if abs(z_score) < 1.6: quant_score += 20
        if abs(funding) < 0.03: quant_score += 15
        if "FVG" in fvg_status: quant_score += 10

    return {
        "symbol": symbol,
        "trend_4h": trend_4h,
        "price": round(curr_price, 6),
        "ema20_15m": round(ema20_val, 6),
        "vwap": vwap_val,
        "vwap_position": vwap_status,
        "smart_money_fvg": fvg_status,
        "rsi": round(rsi_val, 1),
        "adx": round(adx_val, 1),
        "atr": round(float(last["atr"]), 6),
        "z_score": z_score,
        "relative_volume": rvol,
        "funding_rate_pct": funding,
        "quant_score": quant_score
    }, df["close"].pct_change().dropna()

def monte_carlo_probability(returns: pd.Series, entry: float, sl: float, tp1: float, direction: str):
    if len(returns) < 25: return 50.0
    mu, sigma = returns.mean(), returns.std()
    if sigma == 0: return 50.0
    wins = 0
    for _ in range(1000):
        path = entry * np.cumprod(1 + np.random.normal(mu, sigma, 24))
        for p in path:
            if direction == "LONG":
                if p <= sl: break
                if p >= tp1: wins += 1; break
            else:
                if p >= sl: break
                if p <= tp1: wins += 1; break
    return round((wins / 1000) * 100, 1)
