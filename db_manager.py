import os
from datetime import datetime, timezone
from supabase import create_client, Client

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")

def get_client() -> Client:
    if not SUPABASE_URL or not SUPABASE_KEY:
        return None
    return create_client(SUPABASE_URL, SUPABASE_KEY)

def load_settings():
    db = get_client()
    default = {
        "is_active": True, "balance": 10.0, "risk_pct": 0.015,
        "max_daily_trades": 2, "leverage": 10, "min_confidence": 80
    }
    if not db: return default
    try:
        res = db.table("app_settings").select("*").eq("id", 1).execute()
        return res.data[0] if res.data else default
    except Exception:
        return default

def get_today_trades():
    db = get_client()
    if not db: return []
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    try:
        res = db.table("trades_history").select("*").gte("created_at", f"{today}T00:00:00Z").execute()
        return res.data or []
    except Exception:
        return []

def get_open_trades():
    db = get_client()
    if not db: return []
    try:
        res = db.table("trades_history").select("*").eq("status", "OPEN").execute()
        return res.data or []
    except Exception:
        return []

def get_recent_lessons(limit=5):
    db = get_client()
    if not db: return "لا توجد صفقات سابقة بعد."
    try:
        res = db.table("trades_history").select("symbol,direction,status,pnl_usd,ai_reasoning").neq("status", "OPEN").order("created_at", desc=True).limit(limit).execute()
        if not res.data:
            return "لا توجد صفقات مغلقة للتقييم بعد."
        lessons = []
        for t in res.data:
            lessons.append(f"- {t['symbol']} ({t['direction']}): النتيجة {t['status']} ({t['pnl_usd']}$) | السبب كان: {t['ai_reasoning']}")
        return "\n".join(lessons)
    except Exception:
        return "لا توجد بيانات."

def insert_trade(data: dict):
    db = get_client()
    if db:
        db.table("trades_history").insert(data).execute()

def update_trade(trade_id: int, updates: dict):
    db = get_client()
    if db:
        db.table("trades_history").update(updates).eq("id", trade_id).execute()
