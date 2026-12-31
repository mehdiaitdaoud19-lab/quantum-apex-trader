import os
import urllib.parse
import xml.etree.ElementTree as ET
import requests
from pydantic import BaseModel, Field
from typing import Literal
from google import genai
from google.genai import types

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

class TradeDecision(BaseModel):
    decision: Literal["LONG", "SHORT", "WAIT"]
    confidence_score: int = Field(description="نسبة الثقة من 0 إلى 100")
    entry_price: float
    stop_loss: float
    tp1: float
    tp2: float
    technical_summary: str = Field(description="تحليل فني ومؤسسي مركز في سطرين بالعربية")
    risk_warning: str = Field(description="أهم خطر محتمل على هذه الصفقة")

def fetch_crypto_news(symbol: str):
    coin = symbol.split("/")[0]
    try:
        q = urllib.parse.quote(f"{coin} crypto news")
        url = f"https://google.com{q}&hl=en-US&gl=US&ceid=US:en"
        r = requests.get(url, timeout=8)
        root = ET.fromstring(r.content)
        titles = [item.text for item in root.findall(".//item/title")[:3] if item.text]
        return " | ".join(titles) if titles else "لا توجد أخبار عاجلة."
    except Exception:
        return "تعذر جلب الأخبار."

def consult_ai_council(quant_data: dict, btc_data: dict, sentiment: dict, news: str, past_lessons: str) -> TradeDecision:
    if not client:
        return TradeDecision(decision="WAIT", confidence_score=0, entry_price=0, stop_loss=0, tp1=0, tp2=0, technical_summary="مفتاح Gemini مفقود", risk_warning="")

    prompt = f"""
    أنت رئيس مجلس استثمار كمي (Quantum Apex AI). مهمتك إصدار قرار تداول عالي الدقة أو الرفض (WAIT).

    1. حالة السوق العام:
    - البيتكوين: السعر {btc_data['btc_price']}$ | الاتجاه 4H: {btc_data['btc_regime_4h']}
    - مؤشر الخوف والطمع: {sentiment['fear_greed_index']} ({sentiment['sentiment_label']})

    2. البيانات المؤسسية والكمية للعملة:
    {quant_data}

    3. الأخبار الحية للعملة:
    {news}

    4. دروس من صفقاتنا السابقة (تجنب تكرار أي خطأ أدى لخسارة):
    {past_lessons}

    قواعد المجلس الصارمة:
    - يجب أن يتوافق اتجاه الصفقة مع trend_4h للعملة ومع vwap_position.
    - ممنوع LONG إذا كان btc_regime_4h هو BEARISH.
    - إذا كان adx < 22 أو quant_score < 60 اختر WAIT فوراً.
    - اجعل وقف الخسارة (stop_loss) مبنياً على 1.5 * atr، و TP1 بنسبة مخاطرة 1:1.3، و TP2 بنسبة 1:2.2.
    - لا تمنح confidence_score فوق 80 إلا إذا اجتمعت السيولة (relative_volume > 1.2) مع الاتجاه والأخبار.
    """

    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TradeDecision,
                temperature=0.1,
            ),
        )
        return TradeDecision.model_validate_json(response.text)
    except Exception as e:
        return TradeDecision(decision="WAIT", confidence_score=0, entry_price=0, stop_loss=0, tp1=0, tp2=0, technical_summary=f"خطأ: {e}", risk_warning="")
