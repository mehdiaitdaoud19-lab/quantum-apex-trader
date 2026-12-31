import os
import time
import requests
from db_manager import load_settings, get_today_trades, get_open_trades, get_recent_lessons, insert_trade, update_trade
from quant_engine import exchange, get_market_sentiment, get_btc_regime, analyze_asset_quant, monte_carlo_probability
from ai_council import fetch_crypto_news, consult_ai_council

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

def notify(msg: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID: return
    url = f"https://telegram.org{TELEGRAM_TOKEN}/sendMessage"
    requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"}, timeout=10)

def track_live_positions(settings):
    open_trades = get_open_trades()
    for t in open_trades:
        sym = t["symbol"]
        try:
            curr = float(exchange.fetch_ticker(sym)["last"])
            direction = t["direction"]
            entry, sl, tp1, tp2 = t["entry_price"], t["stop_loss"], t["tp1"], t["tp2"]
            risk_usd = round(settings["balance"] * settings["risk_pct"], 2)

            if (direction == "LONG" and curr <= sl) or (direction == "SHORT" and curr >= sl):
                if t["tp1_hit"]:
                    update_trade(t["id"], {"status": "BREAKEVEN", "pnl_usd": 0.0})
                    notify(f"🛡️ *تأمين صفقة `{sym}`:* إغلاق على نقطة الدخول (0.00$).")
                else:
                    update_trade(t["id"], {"status": "LOSS", "pnl_usd": -risk_usd})
                    notify(f"🛑 *ضرب وقف الخسارة:* `{sym}` ({direction}) عند `{curr}$` | `-{risk_usd}$`")
                continue

            if (direction == "LONG" and curr >= tp2) or (direction == "SHORT" and curr <= tp2):
                rr = abs(tp2 - entry) / abs(entry - sl)
                profit = round(risk_usd * rr, 2)
                update_trade(t["id"], {"status": "WIN", "pnl_usd": profit})
                notify(f"🏆 *ضرب الهدف النهائي TP2:* `{sym}` ({direction}) عند `{curr}$` | `+{profit}$` 🎉")
                continue

            if not t["tp1_hit"] and ((direction == "LONG" and curr >= tp1) or (direction == "SHORT" and curr <= tp1)):
                update_trade(t["id"], {"tp1_hit": True, "stop_loss": entry})
                notify(f"🥇 *حقق `{sym}` الهدف الأول TP1 ({curr}$)!*\n🛡️ انقل وقف الخسارة الآن لنقطة الدخول `{entry}$`.")
        except Exception:
            continue

def run_apex_engine():
    settings = load_settings()
    track_live_positions(settings)

    if not settings.get("is_active", True):
        return

    today_trades = get_today_trades()
    if len(today_trades) >= settings["max_daily_trades"]:
        return

    traded_symbols = [t["symbol"] for t in today_trades]
    btc_data = get_btc_regime()
    sentiment = get_market_sentiment()
    past_lessons = get_recent_lessons(5)

    tickers = exchange.fetch_tickers()
    swaps = [(s, float(d.get("quoteVolume") or 0)) for s, d in tickers.items() if s.endswith("/USDT:USDT") or s.endswith("/USDT")]
    swaps.sort(key=lambda x: x[1], reverse=True)
    watchlist = [s for s, _ in swaps[:30] if not s.startswith("BTC/") and s not in traded_symbols]

    candidates = []
    for sym in watchlist:
        try:
            q_data, returns = analyze_asset_quant(sym, btc_data["btc_returns_15m"])
            if q_data["quant_score"] >= 60 and q_data["adx"] >= 22:
                candidates.append((q_data["quant_score"], sym, q_data, returns))
        except Exception:
            continue

    candidates.sort(key=lambda x: x[0], reverse=True)
    count = len(today_trades)

    for score, sym, q_data, returns in candidates[:4]:
        if count >= settings["max_daily_trades"]:
            break
        news = fetch_crypto_news(sym)
        decision = consult_ai_council(q_data, btc_data, sentiment, news, past_lessons)

        if decision.decision == "WAIT" or decision.confidence_score < settings["min_confidence"]:
            continue

        mc_prob = monte_carlo_probability(returns, decision.entry_price, decision.stop_loss, decision.tp1, decision.decision)
        if mc_prob < 58.0:
            continue

        risk_usd = round(settings["balance"] * settings["risk_pct"], 2)
        sl_dist = abs(decision.entry_price - decision.stop_loss)
        if sl_dist == 0: continue
        pos_size = round(risk_usd / (sl_dist / decision.entry_price), 2)
        margin = round(pos_size / settings["leverage"], 2)

        if pos_size < 5.0 or margin > settings["balance"]:
            continue

        insert_trade({
            "symbol": sym, "direction": decision.decision,
            "entry_price": decision.entry_price, "stop_loss": decision.stop_loss,
            "tp1": decision.tp1, "tp2": decision.tp2,
            "confidence": decision.confidence_score, "quant_score": score,
            "ai_reasoning": decision.technical_summary
        })

        msg = (
            f"⚛️ *Quantum Apex V1 — إشارة مؤسسية* ⚛️\n"
            f"🪙 *العملة:* `{sym}` | *الاتجاه:* *{decision.decision}*\n"
            f"🧠 *ثقة المجلس:* `{decision.confidence_score}%` | *التقييم الكمي:* `{score}/100` | *مونت كارلو:* `{mc_prob}%`\n"
            f"📊 *VWAP:* {q_data['vwap_position']} | *FVG:* {q_data['smart_money_fvg']}\n"
            f"💡 *التحليل:* {decision.technical_summary}\n"
            f"⚠️ *المخاطر:* {decision.risk_warning}\n\n"
            f"🎯 *الدخول:* `{decision.entry_price}` | 🛑 *الوقف:* `{decision.stop_loss}`\n"
            f"🥇 *هدف 1:* `{decision.tp1}` | 🏆 *هدف 2:* `{decision.tp2}`\n"
            f"🛡️ *الحجم:* `{pos_size} USDT` | *الهامش ({settings['leverage']}x):* `{margin}$` | *المخاطرة:* `{risk_usd}$`"
        )
        notify(msg)
        count += 1
        time.sleep(1.5)

if __name__ == "__main__":
    run_apex_engine()
