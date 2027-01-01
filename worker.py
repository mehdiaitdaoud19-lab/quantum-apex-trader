import os
import time
import requests
from datetime import datetime
from zoneinfo import ZoneInfo
from db_manager import load_settings, get_today_trades, get_open_trades, get_recent_lessons, insert_trade, update_trade
from quant_engine import exchange, get_market_sentiment, get_btc_regime, analyze_asset_quant, monte_carlo_probability
from ai_council import fetch_crypto_news, consult_ai_council

TELEGRAM_TOKEN = os.environ.get("TELEGRAM_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

def notify(msg: str):
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        requests.post(url, json={"chat_id": TELEGRAM_CHAT_ID, "text": msg, "parse_mode": "Markdown"}, timeout=10)
    except Exception as e:
        print(f"⚠️ خطأ إرسال تيليجرام: {e}")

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
    now_ma = datetime.now(ZoneInfo("Africa/Casablanca"))
    is_hourly_report = (now_ma.minute < 30) or (os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch")# يرسل التقرير في الربع الأول من كل ساع

    settings = load_settings()
    track_live_positions(settings)

    if not settings.get("is_active", True):
        return

    today_trades = get_today_trades()
    count = len(today_trades)

    btc_data = get_btc_regime()
    sentiment = get_market_sentiment()
    btc_regime = btc_data.get("btc_regime_4h", "CHOPPY")
    sent_str = f"{sentiment.get('fear_greed_index', 50)} ({sentiment.get('sentiment_label', 'Neutral')})"

    if count >= settings["max_daily_trades"]:
        if is_hourly_report:
            notify(
                f"📡 *تحديث السوق الساعي ({now_ma.strftime('%H:%M')})*\n"
                f"👑 *BTC:* `{btc_data.get('btc_price', 'N/A')}$` (`{btc_regime}`)\n"
                f"🛑 *الحالة:* تم استيفاء الحد اليومي للصفقات (`{count}/{settings['max_daily_trades']}`)."
            )
        return

    traded_symbols = [t["symbol"] for t in today_trades]
    past_lessons = get_recent_lessons(5)

    # جلب أعلى 110 عملة من حيث حجم التداول
    tickers = exchange.fetch_tickers()
    swaps = [(s, float(d.get("quoteVolume") or 0)) for s, d in tickers.items() if s.endswith("/USDT:USDT") or s.endswith("/USDT")]
    swaps.sort(key=lambda x: x[1], reverse=True)
    watchlist = [s for s, _ in swaps[:110] if not s.startswith("BTC/") and s not in traded_symbols]

    short_candidates = []
    long_candidates = []
    top_short = ("لا يوجد", 0)
    top_long = ("لا يوجد", 0)

    for sym in watchlist:
        try:
            q_data, returns = analyze_asset_quant(sym, btc_data["btc_returns_15m"])
            score = q_data.get("quant_score", 0)
            trend = q_data.get("trend_4h", "BEARISH")

            if trend == "BEARISH" and score > top_short[1]:
                top_short = (sym, score)
            elif trend == "BULLISH" and score > top_long[1]:
                top_long = (sym, score)

            if score >= 70 and q_data.get("adx", 0) >= 22:
                if trend == "BEARISH":
                    short_candidates.append((score, sym, q_data, returns))
                else:
                    long_candidates.append((score, sym, q_data, returns))

            time.sleep(0.12)
        except Exception:
            continue

    # ترتيب الشورت تنازلياً حسب التقييم، ثم اللونغ تنازلياً حسب التقييم
    short_candidates.sort(key=lambda x: x[0], reverse=True)
    long_candidates.sort(key=lambda x: x[0], reverse=True)

    # الأولوية دائماً: أفضل 4 مرشحي SHORT أولاً، يليهم أفضل 3 مرشحي LONG
    prioritized_candidates = short_candidates[:4] + long_candidates[:3]
    trades_opened_now = 0

    for score, sym, q_data, returns in prioritized_candidates:
        if count >= settings["max_daily_trades"]:
            break
        news = fetch_crypto_news(sym)
        decision = consult_ai_council(q_data, btc_data, sentiment, news, past_lessons)

        if decision.decision == "WAIT" or decision.confidence_score < settings["min_confidence"]:
            continue

        mc_prob = monte_carlo_probability(returns, decision.entry_price, decision.stop_loss, decision.tp1, decision.decision)
        if mc_prob < 68.0:
            continue

        risk_usd = round(settings["balance"] * settings["risk_pct"], 2)
        sl_dist = abs(decision.entry_price - decision.stop_loss)
        if sl_dist == 0:
            continue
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
        trades_opened_now += 1
        time.sleep(1.5)

    if is_hourly_report and trades_opened_now == 0:
        pulse_msg = (
            f"📡 *تحديث السوق الساعي — Quantum Apex*\n"
            f"⏰ *الوقت (المغرب):* `{now_ma.strftime('%H:%M')}`\n"
            f"👑 *البيتكوين:* `{btc_data.get('btc_price', 'N/A')}$` | `{btc_regime}`\n"
            f"🌡️ *مزاج السوق:* `{sent_str}`\n"
            f"🎯 *الأولوية:* `SHORT` أولاً ثم `LONG` (مسح `{len(watchlist)}` عملة)\n"
            f"🔻 *أقوى SHORT:* `{top_short[0]}` (`{top_short[1]}/100`)\n"
            f"🟢 *أقوى LONG:* `{top_long[0]}` (`{top_long[1]}/100`)\n"
            f"📊 *صفقات اليوم:* `{count}/{settings['max_daily_trades']}` — لا توجد فرصة مكتملة الشروط حالياً. ⏳"
        )
        notify(pulse_msg)

if __name__ == "__main__":
    run_apex_engine()
