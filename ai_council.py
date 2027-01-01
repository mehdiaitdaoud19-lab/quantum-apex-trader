import os
import json
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
import requests
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from pydantic import BaseModel, Field
from typing import Literal
from google import genai
from google.genai import types

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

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
        url = f"https://news.google.com{q}&hl=en-US&gl=US&ceid=US:en"
        r = requests.get(url, timeout=8)
        root = ET.fromstring(r.content)
        titles = [item.text for item in root.findall(".//item/title")[:4] if item.text]
        return " | ".join(titles) if titles else "لا توجد أخبار عاجلة."
    except Exception:
        return "تعذر جلب الأخبار."

def _call_openrouter(model_id: str, prompt: str, timeout: int = 18) -> dict:
    if not OPENROUTER_API_KEY:
        return {"vote": "SKIP", "note": "غير مفعّل"}
    try:
        r = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com"
            },
            json={
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1
            },
            timeout=timeout
        ).json()
        raw = r["choices"][0]["message"]["content"]
        if "</think>" in raw:
            raw = raw.split("</think>")[-1]
        clean = raw.replace("```json", "").replace("```", "").strip()
        start, end = clean.find("{"), clean.rfind("}") + 1
        return json.loads(clean[start:end])
    except Exception:
        return {"vote": "SKIP", "note": "تجاوز الوقت"}

def brain_2_quant_llama(quant_data: dict, btc_data: dict) -> dict:
    """العقل الثاني: Llama 3.3 70B (عالم الرياضيات والاحتمالات)"""
    prompt = f"""
    أنت عالم رياضيات كمي (Quant). افحص الأرقام فقط وصوّت: SHORT أو LONG أو WAIT.
    البيانات: {json.dumps(quant_data)} | البيتكوين: {btc_data['btc_regime_4h']}
    القواعد الصارمة:
    1. الأولوية القصوى لفرص SHORT عند تحقق الشروط.
    2. ممنوع LONG نهائياً إذا كان البيتكوين BEARISH أو CHOPPY.
    3. ممنوع الدخول إذا adx < 22 أو abs(z_score) > 2.0.
    أجب بـ JSON فقط: {{"vote": "SHORT" أو "LONG" أو "WAIT", "note": "السبب الرياضي في 8 كلمات بالعربية"}}
    """
    return _call_openrouter("meta-llama/llama-3.3-70b-instruct:free", prompt, timeout=15)

def brain_3_reasoning_deepseek(quant_data: dict, btc_data: dict, proposal: TradeDecision) -> dict:
    """العقل الثالث: DeepSeek R1 (المفكر المنطقي العميق)"""
    prompt = f"""
    أنت مدقق استراتيجي عميق التفكير. راجع خطة الصفقة التالية وابحث عن أي ثغرة منطقية (مع العلم أن الاستراتيجية تفضل صفقات SHORT أولاً وتشدد على LONG):
    الخطة: {proposal.decision} | دخول: {proposal.entry_price} | وقف: {proposal.stop_loss} | هدف: {proposal.tp2}
    بيانات العملة: {json.dumps(quant_data)} | البيتكوين: {btc_data['btc_regime_4h']}
    أجب بـ JSON فقط: {{"vote": "SHORT" أو "LONG" أو "WAIT", "note": "خلاصة التفكير في 8 كلمات بالعربية"}}
    """
    return _call_openrouter("deepseek/deepseek-r1:free", prompt, timeout=20)

def brain_4_news_veto_qwen(symbol: str, proposal_dir: str, news: str, sentiment: dict) -> dict:
    """العقل الرابع: Qwen 2.5 72B (حارس الأخبار والمخاطر - يملك حق الفيتو)"""
    prompt = f"""
    أنت مدير مخاطر وأخبار عاجلة. نريد فتح صفقة {proposal_dir} على عملة {symbol}.
    الأخبار الحالية: {news} | مؤشر الخوف والطمع: {sentiment['fear_greed_index']}
    هل يوجد خبر خطير (اختراق، إلغاء إدراج، دعوى قضائية لـ LONG، أو شراكة ضخمة مفاجئة لـ SHORT) يمنع الصفقة؟
    أجب بـ JSON فقط: {{"veto": true أو false, "vote": "{proposal_dir}" أو "WAIT", "note": "حالة الأخبار في 8 كلمات بالعربية"}}
    """
    return _call_openrouter("qwen/qwen-2.5-72b-instruct:free", prompt, timeout=15)

def brain_5_ml_random_forest(quant_data: dict, proposal_dir: str) -> dict:
    """العقل الخامس: خوارزمية تعلم آلي إحصائية (Random Forest) لتقييم جودة الإشارة"""
    try:
        X_train = np.array([
            [30, 35, -0.8, 1.8, -0.01], [28, 65, 0.9, 1.6, 0.01],
            [15, 50, 0.1, 0.7, 0.00],  [35, 25, -2.3, 2.1, -0.06],
            [32, 78, 2.4, 2.0, 0.07],   [26, 42, -0.5, 1.4, 0.00],
            [27, 58, 0.6, 1.5, 0.01],   [18, 45, -1.5, 0.8, -0.02]
        ])
        y_train = np.array([1, 1, 0, 0, 0, 1, 1, 0])

        clf = RandomForestClassifier(n_estimators=50, random_state=42)
        clf.fit(X_train, y_train)

        features = np.array([[
            quant_data["adx"], quant_data["rsi"], quant_data["z_score"],
            quant_data["relative_volume"], quant_data["funding_rate_pct"]
        ]])
        prob_good = round(float(clf.predict_proba(features)[0][1]) * 100, 1)

        if prob_good >= 65.0:
            return {"vote": proposal_dir, "note": f"احتمال ML {prob_good}%"}
        return {"vote": "WAIT", "note": f"ضعف إحصائي ML {prob_good}%"}
    except Exception:
        return {"vote": "SKIP", "note": "تجاوز ML"}

def consult_ai_council(quant_data: dict, btc_data: dict, sentiment: dict, news: str, past_lessons: str) -> TradeDecision:
    if not gemini_client:
        return TradeDecision(decision="WAIT", confidence_score=0, entry_price=0, stop_loss=0, tp1=0, tp2=0, technical_summary="مفتاح Gemini مفقود", risk_warning="")

    prompt = f"""
    أنت رئيس مجلس استثمار كمي (Quantum Apex AI). مهمتك صياغة خطة الصفقة وتحديد الدخول والأهداف بدقة.
    1. البيتكوين: {btc_data['btc_price']}$ ({btc_data['btc_regime_4h']}) | الخوف والطمع: {sentiment['fear_greed_index']}
    2. بيانات العملة: {quant_data}
    3. الأخبار: {news}
    4. دروس سابقة: {past_lessons}

    القواعد الصارمة:
    - استراتيجية المحفظة تعطي الأولوية القصوى لصفقات SHORT أولاً، ثم LONG في المرتبة الثانية.
    - يجب أن يتوافق اتجاه الصفقة مع trend_4h للعملة ومع vwap_position.
    - ممنوع LONG إلا إذا كان btc_regime_4h هو BULLISH صراحةً و quant_score >= 75.
    - إذا كان adx < 22 أو quant_score < 60 اختر WAIT فوراً.
    - اجعل stop_loss مبنياً على 1.5 * atr، و TP1 بنسبة 1:1.3، و TP2 بنسبة 1:2.2.
    """

    try:
        response = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=TradeDecision,
                temperature=0.1,
            ),
        )
        plan = TradeDecision.model_validate_json(response.text)

        if plan.decision == "WAIT":
            return plan

        with ThreadPoolExecutor(max_workers=4) as executor:
            f_llama = executor.submit(brain_2_quant_llama, quant_data, btc_data)
            f_deepseek = executor.submit(brain_3_reasoning_deepseek, quant_data, btc_data, plan)
            f_qwen = executor.submit(brain_4_news_veto_qwen, quant_data["symbol"], plan.decision, news, sentiment)
            f_ml = executor.submit(brain_5_ml_random_forest, quant_data, plan.decision)

            res_llama = f_llama.result()
            res_deepseek = f_deepseek.result()
            res_qwen = f_qwen.result()
            res_ml = f_ml.result()

        if res_qwen.get("veto") is True:
            plan.decision = "WAIT"
            plan.technical_summary = f"🚨 فيتو من حارس الأخبار (Qwen 72B): {res_qwen.get('note', 'خطر إخباري')}"
            return plan

        votes = [plan.decision]
        active_brains = 1
        council_notes = [f"1️⃣ Gemini: {plan.decision}"]

        brains_list = [
            ("2️⃣ Llama70B", res_llama),
            ("3️⃣ DeepSeek-R1", res_deepseek),
            ("4️⃣ Qwen72B", res_qwen),
            ("5️⃣ ML-Quant", res_ml)
        ]

        for label, res in brains_list:
            v = res.get("vote", "SKIP")
            if v in ["LONG", "SHORT", "WAIT"]:
                active_brains += 1
                votes.append(v)
                council_notes.append(f"{label}: {v} ({res.get('note', '')})")

        agree_count = votes.count(plan.decision)
        required = 4 if active_brains == 5 else (3 if active_brains >= 3 else 1)

        if agree_count < required:
            plan.decision = "WAIT"
            plan.technical_summary = f"❌ مرفوض بالتصويت ({agree_count}/{active_brains}) | " + " • ".join(council_notes)
        else:
            plan.confidence_score = min(99, plan.confidence_score + (agree_count * 2))
            plan.technical_summary += f"\n🏛️ *إجماع العقول ({agree_count}/{active_brains}):* " + " | ".join(council_notes)

        return plan
    except Exception as e:
        return TradeDecision(decision="WAIT", confidence_score=0, entry_price=0, stop_loss=0, tp1=0, tp2=0, technical_summary=f"خطأ: {e}", risk_warning="")
