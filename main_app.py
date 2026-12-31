import streamlit as st
import pandas as pd
import plotly.express as px
from db_manager import get_client, load_settings, get_open_trades, get_recent_lessons
from quant_engine import get_btc_regime, get_market_sentiment, analyze_asset_quant
from ai_council import fetch_crypto_news, consult_ai_council

st.set_page_config(page_title="Quantum Apex V1", page_icon="⚛️", layout="wide")
st.markdown("<style>.main {direction: rtl; text-align: right;}</style>", unsafe_allow_html=True)

st.title("⚛️ Quantum Apex V1 — منصة التداول الكمي بالذكاء الاصطناعي")

db = get_client()
settings = load_settings()
btc = get_btc_regime()
sentiment = get_market_sentiment()

# شريط الحالة العلوي
c1, c2, c3, c4 = st.columns(4)
c1.metric("👑 البيتكوين (4H)", f"{btc['btc_price']}$", btc["btc_regime_4h"])
c2.metric("🧭 الخوف والطمع", f"{sentiment['fear_greed_index']} / 100", sentiment["sentiment_label"])
c3.metric("💰 رأس المال", f"{settings['balance']}$")
c4.metric("🛡️ مخاطرة الصفقة", f"{round(settings['balance'] * settings['risk_pct'], 2)}$")

# القائمة الجانبية للتحكم
with st.sidebar:
    st.header("🎛️ إعدادات المحرك والمخاطر")
    if db:
        active = st.toggle("تفعيل الوكيل الآلي", value=settings["is_active"])
        bal = st.number_input("رأس المال ($)", value=float(settings["balance"]), step=1.0)
        risk = st.slider("نسبة المخاطرة (%)", 0.5, 3.0, float(settings["risk_pct"]) * 100, 0.25) / 100
        max_t = st.number_input("أقصى صفقات يومياً", 1, 5, int(settings["max_daily_trades"]))
        lev = st.selectbox("الرافعة المالية", [5, 10, 15, 20], index=1)
        conf = st.slider("الحد الأدنى لثقة AI (%)", 70, 95, int(settings["min_confidence"]), 5)

        if st.button("💾 حفظ وتطبيق", use_container_width=True):
            try:
                db.table("app_settings").upsert({
                    "id": 1, "is_active": active, "balance": bal, "risk_pct": risk,
                    "max_daily_trades": max_t, "leverage": lev, "min_confidence": conf
                }).execute()
                st.success("تم التحديث بنجاح!")
            except Exception as e:
                st.error(f"تعذر الحفظ: {e}")

tab1, tab2, tab3 = st.tabs(["📡 الصفقات الحية والسجل", "🧠 مختبر الفحص الذكي (AI Lab)", "📚 ذاكرة التعلم الذاتي"])

with tab1:
    st.subheader("الصفقات المفتوحة حالياً")
    open_t = get_open_trades()
    if open_t:
        st.dataframe(pd.DataFrame(open_t)[["symbol", "direction", "entry_price", "stop_loss", "tp1", "tp2", "tp1_hit", "confidence"]], use_container_width=True)
    else:
        st.info("لا توجد صفقات مفتوحة حالياً.")

    if db:
        try:
            all_res = db.table("trades_history").select("*").order("created_at", desc=True).limit(100).execute().data
            if all_res:
                df_all = pd.DataFrame(all_res)
                closed = df_all[df_all["status"] != "OPEN"]
                if not closed.empty:
                    st.subheader("📈 منحنى الأرباح التراكمي ($)")
                    closed = closed.sort_values("created_at")
                    closed["cumulative_pnl"] = closed["pnl_usd"].cumsum()
                    fig = px.line(closed, x="created_at", y="cumulative_pnl", markers=True)
                    st.plotly_chart(fig, use_container_width=True)
                st.subheader("السجل الكامل")
                st.dataframe(df_all[["created_at", "symbol", "direction", "status", "pnl_usd", "confidence", "quant_score", "ai_reasoning"]], use_container_width=True)
            else:
                st.caption("سجل الصفقات المغلقة فارغ حالياً — سيظهر هنا بمجرد تنفيذ أول صفقة.")
        except Exception:
            st.warning("جاري تحديث اتصال قاعدة البيانات... أعد تحميل الصفحة بعد لحظات.")

with tab2:
    st.subheader("استشارة مجلس العقول الخمسة لأي عملة")
    sym_input = st.text_input("رمز العملة:", value="SOL/USDT")
    if st.button("🚀 تشغيل التحليل المؤسسي"):
        with st.spinner("جاري استشارة العقول الخمسة وتحليل السيولة والأخبار..."):
            try:
                q_data, _ = analyze_asset_quant(sym_input.upper(), btc["btc_returns_15m"])
                news = fetch_crypto_news(sym_input.upper())
                lessons = get_recent_lessons(5)
                dec = consult_ai_council(q_data, btc, sentiment, news, lessons)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("قرار المجلس", dec.decision)
                m2.metric("نسبة الثقة", f"{dec.confidence_score}%")
                m3.metric("التقييم الكمي", f"{q_data['quant_score']}/100")
                m4.metric("مؤشر ADX", q_data["adx"])

                st.write(f"**📊 موقع السعر من VWAP:** {q_data['vwap_position']} | **فجوات السيولة:** {q_data['smart_money_fvg']}")
                st.success(f"**🧠 خلاصة المجلس:** {dec.technical_summary}")
                st.warning(f"**⚠️ تحذير المخاطر:** {dec.risk_warning}")
                if dec.decision != "WAIT":
                    st.code(f"الدخول: {dec.entry_price} | الوقف: {dec.stop_loss} | هدف 1: {dec.tp1} | هدف 2: {dec.tp2}")
            except Exception as e:
                st.error(f"خطأ أثناء الفحص: {e}")

with tab3:
    st.subheader("الدروس المستفادة المخزنة في ذاكرة AI")
    st.text(get_recent_lessons(10))
