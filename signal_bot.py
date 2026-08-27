"""
AI OTC + Live Forex Signal Bot
================================
Multi-confirmation CALL / PUT / NO TRADE signal engine.

IMPORTANT / DISCLAIMER
-----------------------
- This tool does NOT connect to Quotex directly. Quotex has no official
  public API. Feed it OHLC candle data yourself (CSV export, or a
  legitimate forex/crypto data API such as Twelve Data, Alpha Vantage,
  or ccxt for crypto pairs).
- No signal engine can guarantee 90-95% accuracy. Backtest on historical
  data first, check win-rate / drawdown / losing streaks across
  different market conditions, and only then consider using it on a
  demo account. This is a technical-analysis tool, not financial advice.
- For OTC pairs, only use candle data that actually comes from the OTC
  feed itself. Do not substitute a different forex source's price and
  treat it as if it were the OTC price.

Input format
------------
A pandas DataFrame with columns: ['open', 'high', 'low', 'close']
(volume optional -> 'volume'), indexed in chronological order
(oldest first). One row = one candle.

Usage
-----
    import pandas as pd
    from signal_bot import generate_signal

    df = pd.read_csv("candles.csv")   # columns: open, high, low, close[, volume]
    result = generate_signal(df, pair="EUR/USD OTC", timeframe="1 Minute")
    print(result["message"])
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import math
import pandas as pd
import numpy as np


# ----------------------------------------------------------------------
# 1. INDICATORS
# ----------------------------------------------------------------------

def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False).mean()


def rsi(series: pd.Series, length: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    out = 100 - (100 / (1 + rs))
    return out.fillna(50)


def macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = ema(series, fast) - ema(series, slow)
    signal_line = ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def atr(df: pd.DataFrame, length: int = 14) -> pd.Series:
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / length, adjust=False).mean()


# ----------------------------------------------------------------------
# 2. MARKET STRUCTURE (swings, HH/HL/LH/LL, BOS/CHoCH)
# ----------------------------------------------------------------------

def find_swings(df: pd.DataFrame, left: int = 2, right: int = 2):
    """Simple fractal-based swing high/low detection."""
    highs, lows = df["high"], df["low"]
    swing_high = pd.Series(False, index=df.index)
    swing_low = pd.Series(False, index=df.index)
    for i in range(left, len(df) - right):
        window_h = highs.iloc[i - left:i + right + 1]
        window_l = lows.iloc[i - left:i + right + 1]
        if highs.iloc[i] == window_h.max() and (window_h == window_h.max()).sum() == 1:
            swing_high.iloc[i] = True
        if lows.iloc[i] == window_l.min() and (window_l == window_l.min()).sum() == 1:
            swing_low.iloc[i] = True
    return swing_high, swing_low


def market_structure(df: pd.DataFrame) -> Dict[str, Any]:
    swing_high, swing_low = find_swings(df)
    highs = df["high"][swing_high]
    lows = df["low"][swing_low]

    structure = {
        "trend": "sideways",
        "last_pattern": None,
        "bos": False,
        "choch": False,
        "recent_swing_high": float(highs.iloc[-1]) if len(highs) else None,
        "recent_swing_low": float(lows.iloc[-1]) if len(lows) else None,
    }

    if len(highs) >= 2 and len(lows) >= 2:
        hh = highs.iloc[-1] > highs.iloc[-2]
        hl = lows.iloc[-1] > lows.iloc[-2]
        lh = highs.iloc[-1] < highs.iloc[-2]
        ll = lows.iloc[-1] < lows.iloc[-2]

        if hh and hl:
            structure["trend"] = "bullish"
            structure["last_pattern"] = "HH+HL"
        elif lh and ll:
            structure["trend"] = "bearish"
            structure["last_pattern"] = "LH+LL"
        else:
            structure["trend"] = "sideways"
            structure["last_pattern"] = "mixed"

        # crude BOS/CHoCH: close breaking beyond last opposite swing
        last_close = df["close"].iloc[-1]
        if structure["trend"] == "bullish" and last_close > highs.iloc[-2]:
            structure["bos"] = True
        if structure["trend"] == "bearish" and last_close < lows.iloc[-2]:
            structure["bos"] = True
        # change of character: trend flips vs the swing before last
        if len(highs) >= 3 and len(lows) >= 3:
            prev_trend_bullish = highs.iloc[-2] > highs.iloc[-3] and lows.iloc[-2] > lows.iloc[-3]
            prev_trend_bearish = highs.iloc[-2] < highs.iloc[-3] and lows.iloc[-2] < lows.iloc[-3]
            if prev_trend_bullish and structure["trend"] == "bearish":
                structure["choch"] = True
            if prev_trend_bearish and structure["trend"] == "bullish":
                structure["choch"] = True

    return structure


# ----------------------------------------------------------------------
# 3. SUPPORT / RESISTANCE, LIQUIDITY
# ----------------------------------------------------------------------

def support_resistance_zones(df: pd.DataFrame, lookback: int = 50, tolerance: float = 0.0005):
    recent = df.tail(lookback)
    swing_high, swing_low = find_swings(recent)
    res_levels = sorted(recent["high"][swing_high].unique())
    sup_levels = sorted(recent["low"][swing_low].unique())
    return sup_levels, res_levels


def near_level(price: float, levels: List[float], tolerance: float) -> Optional[float]:
    for lvl in levels:
        if abs(price - lvl) / max(lvl, 1e-9) <= tolerance:
            return lvl
    return None


def liquidity_sweep(df: pd.DataFrame, sup_levels, res_levels, tolerance: float = 0.0005):
    """
    Detects: price wicks beyond a prior swing level (sweep) then closes
    back inside it on the same/most recent candle -> sweep + reclaim.
    """
    last = df.iloc[-1]
    result = {"sell_side_sweep": False, "buy_side_sweep": False, "level": None}

    swept_low = near_level(last["low"], sup_levels, tolerance)
    if swept_low is not None and last["close"] > swept_low:
        result["sell_side_sweep"] = True
        result["level"] = swept_low

    swept_high = near_level(last["high"], res_levels, tolerance)
    if swept_high is not None and last["close"] < swept_high:
        result["buy_side_sweep"] = True
        result["level"] = swept_high

    return result


# ----------------------------------------------------------------------
# 4. CANDLE REACTION
# ----------------------------------------------------------------------

def candle_reaction(df: pd.DataFrame) -> Dict[str, Any]:
    c = df.iloc[-1]
    prev = df.iloc[-2]
    body = abs(c["close"] - c["open"])
    rng = max(c["high"] - c["low"], 1e-9)
    upper_wick = c["high"] - max(c["close"], c["open"])
    lower_wick = min(c["close"], c["open"]) - c["low"]

    body_pct = body / rng
    bullish = c["close"] > c["open"]
    bearish = c["close"] < c["open"]

    engulfing_bull = bullish and (c["close"] > prev["open"]) and (c["open"] < prev["close"]) and (prev["close"] < prev["open"])
    engulfing_bear = bearish and (c["close"] < prev["open"]) and (c["open"] > prev["close"]) and (prev["close"] > prev["open"])

    pin_bull = lower_wick > body * 2 and bullish
    pin_bear = upper_wick > body * 2 and bearish

    if body_pct >= 0.6:
        strength = "strong_bullish" if bullish else "strong_bearish"
    elif body_pct <= 0.25:
        strength = "indecision"
    else:
        strength = "weak"

    return {
        "body_pct": round(float(body_pct), 3),
        "bullish": bullish,
        "bearish": bearish,
        "engulfing_bull": engulfing_bull,
        "engulfing_bear": engulfing_bear,
        "pin_bull": pin_bull,
        "pin_bear": pin_bear,
        "strength": strength,
        "upper_wick_rejection": upper_wick > body,
        "lower_wick_rejection": lower_wick > body,
    }


# ----------------------------------------------------------------------
# 5. FIBONACCI / ROUND NUMBERS / FVG
# ----------------------------------------------------------------------

def fibonacci_levels(swing_low: float, swing_high: float):
    diff = swing_high - swing_low
    return {
        "0.382": swing_high - 0.382 * diff,
        "0.5": swing_high - 0.5 * diff,
        "0.618": swing_high - 0.618 * diff,
    }


def round_number_reaction(price: float, step: float = 0.0050, tolerance: float = 0.0008):
    nearest = round(price / step) * step
    return abs(price - nearest) <= tolerance, nearest


def fair_value_gap(df: pd.DataFrame):
    """3-candle FVG: gap between candle[-3] high/low and candle[-1] low/high."""
    if len(df) < 3:
        return {"bullish_fvg": False, "bearish_fvg": False}
    c1, c3 = df.iloc[-3], df.iloc[-1]
    bullish_fvg = c3["low"] > c1["high"]
    bearish_fvg = c3["high"] < c1["low"]
    return {"bullish_fvg": bullish_fvg, "bearish_fvg": bearish_fvg}


# ----------------------------------------------------------------------
# 6. SCORING + SIGNAL DECISION
# ----------------------------------------------------------------------

@dataclass
class SignalResult:
    direction: str  # "CALL", "PUT", "NO TRADE"
    confidence: int
    confirmations: List[str] = field(default_factory=list)
    reason: str = ""
    message: str = ""


def generate_signal(df: pd.DataFrame, pair: str = "EUR/USD OTC",
                     timeframe: str = "1 Minute", min_score_to_trade: int = 8) -> Dict[str, Any]:
    """
    Runs the full multi-confirmation pipeline on the given OHLC dataframe
    and returns a dict with the decision + a formatted message.
    """
    df = df.copy().reset_index(drop=True)
    if len(df) < 60:
        return _no_trade("Kaafi candles available nahi hain (kam az kam ~60 chahiye).", pair, timeframe)

    close = df["close"]
    df["ema20"] = ema(close, 20)
    df["ema50"] = ema(close, 50)
    df["ema200"] = ema(close, 200) if len(df) >= 200 else np.nan
    df["rsi14"] = rsi(close, 14)
    macd_line, signal_line, hist = macd(close)
    df["macd_hist"] = hist
    df["atr14"] = atr(df, 14)

    structure = market_structure(df)
    sup_levels, res_levels = support_resistance_zones(df)
    sweep = liquidity_sweep(df, sup_levels, res_levels)
    reaction = candle_reaction(df)
    fvg = fair_value_gap(df)

    last = df.iloc[-1]
    atr_pct = last["atr14"] / last["close"] if last["close"] else 0
    volatility_ok = 0.00005 < atr_pct < 0.01  # filters dead-flat and abnormal spikes; tune per instrument

    round_hit, round_level = round_number_reaction(last["close"])

    score = 0
    call_conf: List[str] = []
    put_conf: List[str] = []

    # --- Market structure (+2) ---
    if structure["trend"] == "bullish" or structure["choch"] or structure["bos"]:
        if structure["trend"] == "bullish":
            score += 2
            call_conf.append("Market Structure (bullish)")
    if structure["trend"] == "bearish":
        score += 2
        put_conf.append("Market Structure (bearish)")

    # --- Support / Resistance (+2) ---
    near_sup = near_level(last["close"], sup_levels, 0.0005) is not None
    near_res = near_level(last["close"], res_levels, 0.0005) is not None
    if near_sup:
        score += 2
        call_conf.append("Support Zone")
    if near_res:
        score += 2
        put_conf.append("Resistance Zone")

    # --- Liquidity sweep (+2) ---
    if sweep["sell_side_sweep"]:
        score += 2
        call_conf.append("Sell-side Liquidity Sweep")
    if sweep["buy_side_sweep"]:
        score += 2
        put_conf.append("Buy-side Liquidity Sweep")

    # --- Candle reaction (+2) ---
    if reaction["bullish"] and reaction["strength"] in ("strong_bullish",) or reaction["engulfing_bull"] or reaction["pin_bull"]:
        score += 2
        call_conf.append("Bullish Candle Reaction")
    if reaction["bearish"] and reaction["strength"] in ("strong_bearish",) or reaction["engulfing_bear"] or reaction["pin_bear"]:
        score += 2
        put_conf.append("Bearish Candle Reaction")

    # --- Price action / momentum (+2) ---
    if reaction["strength"] == "strong_bullish":
        score += 2
        call_conf.append("Bullish Price Action")
    if reaction["strength"] == "strong_bearish":
        score += 2
        put_conf.append("Bearish Price Action")

    # --- EMA trend filter (+1) ---
    if last["ema20"] > last["ema50"]:
        score += 1
        call_conf.append("EMA Trend")
    elif last["ema20"] < last["ema50"]:
        score += 1
        put_conf.append("EMA Trend")

    # --- RSI (+1) ---
    if last["rsi14"] > 50:
        score += 1
        call_conf.append("RSI Momentum")
    elif last["rsi14"] < 50:
        score += 1
        put_conf.append("RSI Momentum")

    # --- MACD (+1) ---
    if last["macd_hist"] > 0:
        score += 1
        call_conf.append("MACD")
    elif last["macd_hist"] < 0:
        score += 1
        put_conf.append("MACD")

    # --- FVG (+1) ---
    if fvg["bullish_fvg"]:
        score += 1
        call_conf.append("Bullish FVG")
    if fvg["bearish_fvg"]:
        score += 1
        put_conf.append("Bearish FVG")

    # --- Round number (+1) ---
    if round_hit:
        score += 1
        if reaction["bullish"]:
            call_conf.append("Round Number Reaction")
        else:
            put_conf.append("Round Number Reaction")

    # --- Volatility (+1) ---
    if volatility_ok:
        score += 1
    else:
        return _no_trade("Volatility bohot kam ya ghair-mamooli zyada hai.", pair, timeframe)

    # Conflicting signals check
    if len(call_conf) >= 3 and len(put_conf) >= 3:
        return _no_trade("Indicators aapas mein conflict kar rahe hain.", pair, timeframe)

    if structure["trend"] == "sideways":
        return _no_trade("Market sideways/range mein hai, structure واضح نہیں۔", pair, timeframe)

    direction = None
    confirmations = []
    if len(call_conf) > len(put_conf) and score >= min_score_to_trade and (near_sup or sweep["sell_side_sweep"]):
        direction = "CALL"
        confirmations = call_conf
    elif len(put_conf) > len(call_conf) and score >= min_score_to_trade and (near_res or sweep["buy_side_sweep"]):
        direction = "PUT"
        confirmations = put_conf

    if direction is None:
        return _no_trade("Required confirmations poori nahi hui.", pair, timeframe)

    confidence = min(95, 50 + score * 3)  # capped; see disclaimer, this is not a statistical guarantee

    reason = ("Support par liquidity sweep ke baad bullish rejection aur structure confirmation."
              if direction == "CALL" else
              "Resistance par liquidity sweep ke baad bearish rejection aur structure confirmation.")

    message = _format_message(pair, timeframe, direction, confidence, confirmations, reason)

    return {
        "direction": direction,
        "confidence": confidence,
        "confirmations": confirmations,
        "score": score,
        "structure": structure,
        "reason": reason,
        "message": message,
    }


def _no_trade(reason: str, pair: str, timeframe: str) -> Dict[str, Any]:
    message = f"🤖 AI SIGNAL\n\nPair: {pair}\nTimeframe: {timeframe}\n\n⚪ NO TRADE\n\nReason: {reason}"
    return {"direction": "NO TRADE", "confidence": 0, "confirmations": [], "reason": reason, "message": message}


def _format_message(pair, timeframe, direction, confidence, confirmations, reason) -> str:
    emoji = "🟢" if direction == "CALL" else "🔴"
    conf_lines = "\n".join(f"✅ {c}" for c in confirmations)
    return (
        f"🤖 AI SIGNAL\n\n"
        f"Pair: {pair}\n"
        f"Timeframe: {timeframe}\n\n"
        f"{emoji} {direction}\n\n"
        f"Entry: Next Candle\n"
        f"Expiry: {timeframe}\n\n"
        f"Confidence: {confidence}%\n\n"
        f"Confirmations:\n{conf_lines}\n\n"
        f"Reason:\n{reason}"
    )


# ----------------------------------------------------------------------
# 7. EXAMPLE / QUICK TEST WITH SYNTHETIC DATA
# ----------------------------------------------------------------------

if __name__ == "__main__":
    # Small synthetic OHLC sample just to prove the pipeline runs.
    # Replace this with real candle data (CSV export or a data API).
    np.random.seed(42)
    n = 250
    price = 1.1000 + np.cumsum(np.random.normal(0, 0.0004, n))
    df_demo = pd.DataFrame({
        "open": price + np.random.normal(0, 0.0001, n),
        "close": price,
        "high": price + np.abs(np.random.normal(0, 0.0003, n)),
        "low": price - np.abs(np.random.normal(0, 0.0003, n)),
    })

    result = generate_signal(df_demo, pair="EUR/USD OTC", timeframe="1 Minute")
    print(result["message"])
