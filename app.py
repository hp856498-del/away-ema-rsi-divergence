import re
from datetime import datetime, time, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import ccxt
import numpy as np
import pandas as pd
import pytz
import requests
from requests.adapters import HTTPAdapter
import streamlit as st
import ta

# Page configuration
st.set_page_config(page_title="Merged Crypto Screener", layout="wide")
st.title("🔀 EMA Away & RSI Divergence Screener")

IST = pytz.timezone("Asia/Kolkata")

EXCHANGE_OPTIONS = {
    "Binance": "binance",
    "Bybit": "bybit",
    "OKX": "okx",
}

LOOKBACK_OPTIONS_AWAY = [2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 60, 70, 90, 100]
LOOKBACK_OPTIONS_BREAKOUT = [2, 3, 4, 5, 7, 10, 15, 20, 30, 40, 50, 60, 70, 90, 100]

INTERVAL_MS = {
    "15m": 15 * 60 * 1000,
    "30m": 30 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "2h": 2 * 60 * 60 * 1000,
    "3h": 3 * 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "1d": 24 * 60 * 60 * 1000,
}

# ================= SESSION STATE =================
if "ema_res_df" not in st.session_state:
    st.session_state.ema_res_df = None
if "ema_final_df" not in st.session_state:
    st.session_state.ema_final_df = None
if "ema_exchange_label" not in st.session_state:
    st.session_state.ema_exchange_label = "Binance"
if "ema_counts" not in st.session_state:
    st.session_state.ema_counts = None
if "ema_error" not in st.session_state:
    st.session_state.ema_error = None

if "rsi_df_res" not in st.session_state:
    st.session_state.rsi_df_res = None
if "rsi_meta" not in st.session_state:
    st.session_state.rsi_meta = None

if "common_triggered" not in st.session_state:
    st.session_state.common_triggered = False


# ================= SHARED HELPERS =================
def normalize_coin_key(symbol: str) -> str:
    """Normalize 'ETH/USDT', 'ETHUSDT', 'ETH-USDT' -> 'ETHUSDT' for cross-screener matching."""
    return re.sub(r"[^A-Za-z0-9]", "", str(symbol or "")).upper()


@st.cache_resource(show_spinner=False)
def get_http_session():
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=1)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


# ================= LEFT: EMA AWAY & BREAKOUT FUNCTIONS =================
@st.cache_resource(show_spinner=False)
def get_cached_exchange(exchange_id: str):
    """Create and cache a single CCXT spot exchange instance with loaded markets."""
    exchange_cls = getattr(ccxt, exchange_id)
    opts = {"defaultType": "spot"}
    if exchange_id == "binance":
        opts["fetchMarkets"] = ["spot"]
    ex = exchange_cls({
        "enableRateLimit": True,
        "timeout": 20000,
        "options": opts,
    })
    try:
        ex.load_markets()
    except Exception:
        if exchange_id == "binance":
            try:
                ex.options["fetchMarkets"] = ["spot"]
                ex.load_markets(True)
            except Exception:
                pass
    return ex


@st.cache_data(ttl=300, show_spinner=False)
def get_top_exchange_symbols(exchange_id: str, limit: int):
    """Fetch top active USDT spot trading pairs sorted by 24h volume for selected exchange."""
    try:
        ex = get_cached_exchange(exchange_id)
        try:
            tickers = ex.fetch_tickers()
        except Exception:
            if exchange_id == "binance":
                markets = ex.markets if getattr(ex, "markets", None) else ex.load_markets()
                spot_symbols = [
                    s for s, m in markets.items()
                    if m.get("spot") and s.endswith("/USDT") and m.get("active", True)
                    and not any(x in s for x in ["UP/", "DOWN/", "BEAR/", "BULL/"])
                ]
                return spot_symbols[:limit]
            raise

        usdt_pairs = []
        for symbol, ticker in tickers.items():
            if not symbol.endswith("/USDT"):
                continue
            if any(x in symbol for x in ["UP/", "DOWN/", "BEAR/", "BULL/"]):
                continue

            quote_vol = ticker.get("quoteVolume")
            if quote_vol is None:
                info = ticker.get("info") or {}
                for k in ("turnover24h", "volCcy24h", "quoteVolume"):
                    if info.get(k) is not None:
                        try:
                            quote_vol = float(info[k])
                            break
                        except (ValueError, TypeError):
                            pass

            if quote_vol is not None and float(quote_vol) > 0:
                usdt_pairs.append({
                    "symbol": symbol,
                    "volume": float(quote_vol),
                })

        usdt_pairs = sorted(usdt_pairs, key=lambda x: x["volume"], reverse=True)
        return [p["symbol"] for p in usdt_pairs[:limit]]
    except Exception as e:
        st.error(f"Error fetching symbols from {exchange_id.upper()}: {e}")
        return []


@st.cache_data(ttl=180, show_spinner=False)
def fetch_ohlcv_cached(exchange_id: str, symbol: str, timeframe: str, limit: int):
    """Fetch and cache OHLCV data for faster repeated scans."""
    ex = get_cached_exchange(exchange_id)
    try:
        req_limit = min(limit, 1000) if ex.id == "bybit" else limit
        ohlcv = ex.fetch_ohlcv(symbol, timeframe, limit=req_limit)
        if not ohlcv:
            return None, None
        df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["datetime_ist"] = pd.to_datetime(df["timestamp"], unit="ms").dt.tz_localize("UTC").dt.tz_convert(IST)
        df = df.iloc[:-1].reset_index(drop=True)
        return df, None
    except Exception as e:
        return None, f"{symbol} ({timeframe}): {str(e)[:120]}"


def prepare_ema_series(df, ema_period):
    """Precompute EMA series once per dataframe for fast timestamp lookup."""
    if df is None or len(df) < ema_period:
        return None
    out = df[["datetime_ist", "close"]].copy()
    out["ema"] = out["close"].ewm(span=ema_period, adjust=False).mean()
    return out


def get_ema_at_timestamp_fast(ema_df, target_time):
    """Fast lookup of EMA value at or just before target_time."""
    if ema_df is None or ema_df.empty:
        return None
    idx = ema_df["datetime_ist"].searchsorted(target_time, side="right") - 1
    if idx >= 0:
        return float(ema_df.iloc[idx]["ema"])
    return None


def calculate_closest_ema_distance(high, low, ema_val):
    """Calculate whether High or Low is closer to EMA and return percentage string."""
    if ema_val is None or pd.isna(ema_val) or ema_val == 0:
        return "N/A"

    diff_high = abs(high - ema_val)
    diff_low = abs(low - ema_val)

    if diff_high <= diff_low:
        pct = ((high - ema_val) / ema_val) * 100
        sign = "+" if pct >= 0 else ""
        return f"High({sign}{pct:.2f}%)"
    else:
        pct = ((low - ema_val) / ema_val) * 100
        sign = "+" if pct >= 0 else ""
        return f"Low({sign}{pct:.2f}%)"


def is_large_breakout_candle(away_high, away_low, breakout_high, breakout_low, multiplier=1.70):
    """Whether breakout candle's full range is at least the requested multiple."""
    away_range = float(away_high) - float(away_low)
    breakout_range = float(breakout_high) - float(breakout_low)
    return away_range > 0 and breakout_range >= away_range * multiplier


def get_breakout_size_markers(
    away_high,
    away_low,
    previous_high,
    previous_low,
    breakout_high,
    breakout_low,
):
    """Return star flags, including 2.30x setups that also exceed prior-candle range."""
    away_range = float(away_high) - float(away_low)
    previous_range = float(previous_high) - float(previous_low)
    breakout_range = float(breakout_high) - float(breakout_low)

    star = is_large_breakout_candle(
        away_high,
        away_low,
        breakout_high,
        breakout_low,
        multiplier=1.70,
    )
    if not star:
        return False, False, False, False

    two_x_away = is_large_breakout_candle(
        away_high,
        away_low,
        breakout_high,
        breakout_low,
        multiplier=2.30,
    )
    two_stars = two_x_away or (
        previous_range > 0
        and breakout_range >= previous_range * 1.60
    )
    two_x_away_two_stars = (
        two_x_away
        and previous_range > 0
        and breakout_range >= previous_range * 1.60
    )

    return star, two_stars, two_x_away, two_x_away_two_stars


def check_away_and_breakout(
    df_scan,
    ema_1h_51_df,
    ema_4h_51_df,
    ema_4h_101_df,
    ema_period,
    breakout_type,
    vol_mode,
    vol_condition,
    vol_lookback,
    date_filter_enabled,
    start_datetime,
    end_datetime,
    skip_htf_dist=False,
):
    """Scan dataframe for EMA away + chosen Volume/BB filter + Breakout using fast array indexing."""
    min_required = max(ema_period + vol_lookback + 5, 25)
    n_rows = len(df_scan) if df_scan is not None else 0
    if df_scan is None or n_rows < min_required:
        return []

    close_series = df_scan["close"]
    ema_series = close_series.ewm(span=ema_period, adjust=False).mean()
    tf_ema_51_arr = close_series.ewm(span=51, adjust=False).mean().to_numpy(dtype=float)
    tf_ema_101_arr = close_series.ewm(span=101, adjust=False).mean().to_numpy(dtype=float)

    bb_middle = close_series.rolling(window=20).mean()
    bb_std = close_series.rolling(window=20).std(ddof=0)
    bb_upper_arr = (bb_middle + (2 * bb_std)).to_numpy()
    bb_lower_arr = (bb_middle - (2 * bb_std)).to_numpy()

    high_arr = df_scan["high"].to_numpy(dtype=float)
    low_arr = df_scan["low"].to_numpy(dtype=float)
    open_arr = df_scan["open"].to_numpy(dtype=float)
    close_arr = close_series.to_numpy(dtype=float)
    vol_arr = df_scan["volume"].to_numpy(dtype=float)
    ema_arr = ema_series.to_numpy(dtype=float)
    times_list = df_scan["datetime_ist"].tolist()

    matches = []
    start_index = max(ema_period, vol_lookback if "Previous Candles" in vol_mode else 0)

    for i in range(start_index, n_rows - 1):
        c_time = times_list[i]

        if date_filter_enabled:
            if not (start_datetime <= c_time <= end_datetime):
                continue

        high = high_arr[i]
        low = low_arr[i]
        open_p = open_arr[i]
        close_p = close_arr[i]
        vol = vol_arr[i]
        ema = ema_arr[i]

        is_away_above = (low > ema) and (high > ema) and (open_p > ema) and (close_p > ema)
        is_away_below = (high < ema) and (low < ema) and (open_p < ema) and (close_p < ema)

        if not (is_away_above or is_away_below):
            continue

        bb_upper = bb_upper_arr[i]
        bb_lower = bb_lower_arr[i]

        if vol_mode == "Away from Bollinger Band":
            if np.isnan(bb_upper) or np.isnan(bb_lower):
                continue
            outside_upper_bb = (low > bb_upper) and (high > bb_upper) and (open_p > bb_upper) and (close_p > bb_upper)
            outside_lower_bb = (high < bb_lower) and (low < bb_lower) and (open_p < bb_lower) and (close_p < bb_lower)
            if not (outside_upper_bb or outside_lower_bb):
                continue

        if vol_lookback > 0:
            prev_vols = vol_arr[i - vol_lookback : i]
            if vol_mode == "Away Candle Vol vs Previous Candles (Higher)":
                if not np.all(vol > prev_vols):
                    continue
            elif vol_mode == "Away Candle Vol vs Previous Candles (Lower)":
                if not np.all(vol < prev_vols):
                    continue

        bollinger_tags = []
        if not np.isnan(bb_upper) and high >= bb_upper:
            bollinger_tags.append("(BU)")
        if not np.isnan(bb_lower) and low <= bb_lower:
            bollinger_tags.append("(BD)")
        bollinger_tag = " ".join(bollinger_tags)

        for offset in range(1, 4):
            breakout_idx = i + offset
            if breakout_idx >= n_rows:
                break

            b_high = high_arr[breakout_idx]
            b_low = low_arr[breakout_idx]
            b_close = close_arr[breakout_idx]
            b_vol = vol_arr[breakout_idx]

            if vol_mode == "Breakout Vol vs Away Vol":
                if vol_condition == "Higher Volume (Breakout Vol > Away Vol)" and b_vol <= vol:
                    continue
                elif vol_condition == "Lower Volume (Breakout Vol < Away Vol)" and b_vol >= vol:
                    continue

            if vol_mode == "Breakout Candle Vol vs Previous Candles":
                if breakout_idx - vol_lookback < 0:
                    continue
                b_prev_vols = vol_arr[breakout_idx - vol_lookback : breakout_idx]
                if not np.all(b_vol > b_prev_vols):
                    continue

            breakout_detected = False
            direction = ""

            if breakout_type == "High/Low Breakout" and b_high > high:
                breakout_detected = True
                direction = "Bullish High Break"
            elif breakout_type == "Close Breakout" and b_close > high:
                breakout_detected = True
                direction = "Bullish Close Break"

            if not breakout_detected:
                if breakout_type == "High/Low Breakout" and b_low < low:
                    breakout_detected = True
                    direction = "Bearish Low Break"
                elif breakout_type == "Close Breakout" and b_close < low:
                    breakout_detected = True
                    direction = "Bearish Close Break"

            if breakout_detected:
                position_tag = "(U)" if is_away_above else "(D)"
                (
                    large_breakout_candle,
                    double_large_breakout_candle,
                    very_large_breakout_candle,
                    very_large_double_star_breakout_candle,
                ) = get_breakout_size_markers(
                    high,
                    low,
                    high_arr[i - 1],
                    low_arr[i - 1],
                    b_high,
                    b_low,
                )

                ema_4h_51 = get_ema_at_timestamp_fast(ema_4h_51_df, c_time)
                ema_4h_101 = get_ema_at_timestamp_fast(ema_4h_101_df, c_time)

                if ema_4h_51 is not None and ema_4h_101 is not None:
                    trend_symbol = "🟢" if ema_4h_51 > ema_4h_101 else "🔴"
                else:
                    trend_symbol = "⚪"

                tf_51_val = tf_ema_51_arr[i]
                tf_101_val = tf_ema_101_arr[i]
                tf_trend_symbol = "🔵" if tf_51_val > tf_101_val else "🟠"

                if skip_htf_dist:
                    dist_1h_51 = "N/A"
                    dist_4h_51 = "N/A"
                    dist_4h_101 = "N/A"
                else:
                    ema_1h_51 = get_ema_at_timestamp_fast(ema_1h_51_df, c_time)
                    dist_1h_51 = calculate_closest_ema_distance(high, low, ema_1h_51)
                    dist_4h_51 = calculate_closest_ema_distance(high, low, ema_4h_51)
                    dist_4h_101 = calculate_closest_ema_distance(high, low, ema_4h_101)

                matches.append({
                    "trend_symbol": trend_symbol,
                    "tf_trend_symbol": tf_trend_symbol,
                    "position_tag": position_tag,
                    "bollinger_tag": bollinger_tag,
                    "large_breakout_candle": large_breakout_candle,
                    "double_large_breakout_candle": double_large_breakout_candle,
                    "very_large_breakout_candle": very_large_breakout_candle,
                    "very_large_double_star_breakout_candle": very_large_double_star_breakout_candle,
                    "is_away_below": is_away_below,
                    "is_away_above": is_away_above,
                    "Away Candle Time (IST)": c_time.strftime("%Y-%m-%d %H:%M"),
                    "Away Price (High/Low)": f"{high} / {low}",
                    "Away Vol": f"{vol:,.2f}",
                    "1h 51 EMA Dist": dist_1h_51,
                    "4h 51 EMA Dist": dist_4h_51,
                    "4h 101 EMA Dist": dist_4h_101,
                    "Breakout Candle Time (IST)": times_list[breakout_idx].strftime("%Y-%m-%d %H:%M"),
                    "Breakout Offset": f"{offset} candle(s) after",
                    "Breakout Close": b_close,
                    "Breakout Vol": f"{b_vol:,.2f}",
                    "Type": direction,
                })
                break

    return matches


def process_single_symbol(
    exchange_id,
    symbol,
    tf_option,
    ema_option,
    breakout_option,
    vol_mode,
    vol_condition,
    vol_lookback,
    enable_date,
    start_datetime,
    end_datetime,
    candle_limit,
    skip_htf_dist=False,
):
    df_scan, err_scan = fetch_ohlcv_cached(exchange_id, symbol, tf_option, candle_limit)
    if df_scan is None:
        return [], err_scan

    if skip_htf_dist:
        ema_1h_51_df = None
        ema_4h_51_df = None
        ema_4h_101_df = None
    else:
        df_1h, _ = fetch_ohlcv_cached(exchange_id, symbol, "1h", candle_limit) if tf_option != "1h" else (df_scan, None)
        df_4h, _ = fetch_ohlcv_cached(exchange_id, symbol, "4h", candle_limit) if tf_option != "4h" else (df_scan, None)
        ema_1h_51_df = prepare_ema_series(df_1h, 51)
        ema_4h_51_df = prepare_ema_series(df_4h, 51)
        ema_4h_101_df = prepare_ema_series(df_4h, 101)

    matches = check_away_and_breakout(
        df_scan,
        ema_1h_51_df,
        ema_4h_51_df,
        ema_4h_101_df,
        ema_option,
        breakout_option,
        vol_mode,
        vol_condition,
        vol_lookback,
        enable_date,
        start_datetime,
        end_datetime,
        skip_htf_dist=skip_htf_dist,
    )

    symbol_results = []
    for match in matches:
        match["coin_name"] = symbol
        match["coin_key"] = normalize_coin_key(symbol)
        label_parts = [symbol]
        if match.get("very_large_double_star_breakout_candle"):
            label_parts.insert(0, "(2) ⭐⭐")
        elif match.get("very_large_breakout_candle"):
            label_parts.insert(0, "(2) ⭐")
        elif match.get("double_large_breakout_candle"):
            label_parts.insert(0, "⭐⭐")
        elif match.get("large_breakout_candle"):
            label_parts.insert(0, "⭐")
        if match["bollinger_tag"]:
            label_parts.append(match["bollinger_tag"])
        label_parts.append(match["position_tag"])
        coin_label = " ".join(label_parts)
        tf_prefix = f"{match['tf_trend_symbol']} " if match.get("tf_trend_symbol") else ""
        match["Symbol"] = f"{match['trend_symbol']} {tf_prefix}{coin_label}"

        if match.get("is_away_below") and "Bullish" in match.get("Type", ""):
            match["ema_color"] = "Green"
        elif match.get("is_away_above") and "Bearish" in match.get("Type", ""):
            match["ema_color"] = "Red"
        else:
            match["ema_color"] = "Neutral"

        symbol_results.append(match)

    return symbol_results, None


def style_breakout_symbol(row):
    """Color and bold only the requested Symbol cells in the results table."""
    styles = [""] * len(row)
    symbol_column = row.index.get_loc("Symbol")
    symbol = str(row.get("Symbol", ""))
    breakout_type = str(row.get("Type", ""))

    if "(D)" in symbol and "Bullish" in breakout_type:
        styles[symbol_column] = "color: #16803c; font-weight: bold;"
    elif "(U)" in symbol and "Bearish" in breakout_type:
        styles[symbol_column] = "color: #dc2626; font-weight: bold;"

    return styles


# ================= RIGHT: RSI DIVERGENCE FUNCTIONS =================
@st.cache_data(ttl=300, show_spinner=False)
def get_top_coins_binance_rsi(limit):
    try:
        session = get_http_session()
        url = "https://api.binance.com/api/v3/ticker/24hr"
        data = session.get(url, timeout=10).json()
        usdt_pairs = [d for d in data if isinstance(d, dict) and d["symbol"].endswith("USDT")]
        sorted_pairs = sorted(usdt_pairs, key=lambda x: float(x["quoteVolume"]), reverse=True)
        return [d["symbol"] for d in sorted_pairs[:limit]]
    except Exception as e:
        st.error(f"Failed to fetch coins: {e}")
        return []


@st.cache_data(ttl=120, show_spinner=False)
def get_klines_cached_rsi(symbol, interval, target_date_str):
    session = get_http_session()
    target_date = datetime.strptime(target_date_str, "%Y-%m-%d").date()
    now_ist = datetime.now(IST)
    days_ago = max(0, (now_ist.date() - target_date).days)

    interval_ms = INTERVAL_MS[interval]
    url = "https://api.binance.com/api/v3/klines"

    if days_ago <= 2:
        resp = session.get(url, params={"symbol": symbol, "interval": interval, "limit": 500}, timeout=8)
        resp.raise_for_status()
        rows = resp.json()
    else:
        end_dt_ist = IST.localize(datetime.combine(target_date + timedelta(days=1), time(23, 59, 59)))
        end_ms = int(end_dt_ist.timestamp() * 1000)

        warmup_days = 4 if interval == "15m" else 7
        start_dt_ist = IST.localize(datetime.combine(target_date - timedelta(days=warmup_days), time(0, 0, 0)))
        start_ms = int(start_dt_ist.timestamp() * 1000)

        rows = []
        cursor = start_ms
        while cursor <= end_ms:
            params = {
                "symbol": symbol,
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms,
                "limit": 1000,
            }
            resp = session.get(url, params=params, timeout=10)
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            rows.extend(batch)
            last_open_time = batch[-1][0]
            next_cursor = last_open_time + interval_ms
            if next_cursor <= cursor or len(batch) < 1000:
                break
            cursor = next_cursor

    df = pd.DataFrame(rows, columns=[
        "time", "open", "high", "low", "close", "volume",
        "ct", "qav", "nt", "tb", "tq", "ignore",
    ])
    if df.empty:
        return df
    df = df.drop_duplicates(subset=["time"]).sort_values("time").reset_index(drop=True)
    df["close"] = df["close"].astype(float)
    df["high"] = df["high"].astype(float)
    df["low"] = df["low"].astype(float)
    df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True).dt.tz_convert(IST)
    return df


def get_pivot_highs(df, left, right, recent_right):
    highs = df["high"].values
    n = len(highs)
    pivot_set = set()

    for i in range(left, n - right):
        window = highs[i - left : i + right + 1]
        if highs[i] >= max(window):
            pivot_set.add(i)

    if recent_right < right:
        start = max(left, n - right - recent_right) if recent_right > 0 else max(left, n - right)
        end = n - recent_right if recent_right > 0 else n
        for i in range(start, end):
            if i < left:
                continue
            r = recent_right if recent_right > 0 else 0
            window = highs[i - left : i + r + 1] if r > 0 else highs[i - left : i + 1]
            if len(window) == 0:
                continue
            if highs[i] >= max(window):
                pivot_set.add(i)

    return sorted(pivot_set)


def get_pivot_lows(df, left, right, recent_right):
    lows = df["low"].values
    n = len(lows)
    pivot_set = set()

    for i in range(left, n - right):
        window = lows[i - left : i + right + 1]
        if lows[i] <= min(window):
            pivot_set.add(i)

    if recent_right < right:
        start = max(left, n - right - recent_right) if recent_right > 0 else max(left, n - right)
        end = n - recent_right if recent_right > 0 else n
        for i in range(start, end):
            if i < left:
                continue
            r = recent_right if recent_right > 0 else 0
            window = lows[i - left : i + r + 1] if r > 0 else lows[i - left : i + 1]
            if len(window) == 0:
                continue
            if lows[i] <= min(window):
                pivot_set.add(i)

    return sorted(pivot_set)


def check_divergence(df, left, right, recent_right):
    df = df.copy()
    df["rsi"] = ta.momentum.RSIIndicator(df["close"], window=14).rsi().values

    piv_highs = get_pivot_highs(df, left, right, recent_right)
    piv_lows = get_pivot_lows(df, left, right, recent_right)

    results = []

    for i in range(1, len(piv_highs)):
        prev_idx = piv_highs[i - 1]
        curr_idx = piv_highs[i]

        if pd.isna(df["rsi"][prev_idx]) or pd.isna(df["rsi"][curr_idx]):
            continue

        price_prev = df["high"][prev_idx]
        price_curr = df["high"][curr_idx]
        rsi_prev = df["rsi"][prev_idx]
        rsi_curr = df["rsi"][curr_idx]

        if curr_idx - prev_idx < left:
            continue

        if price_curr > price_prev and rsi_curr < rsi_prev:
            results.append({
                "time": df["time"][curr_idx],
                "type": "Bearish",
                "rsi": round(rsi_curr, 2),
                "price": round(price_curr, 6),
            })

    for i in range(1, len(piv_lows)):
        prev_idx = piv_lows[i - 1]
        curr_idx = piv_lows[i]

        if pd.isna(df["rsi"][prev_idx]) or pd.isna(df["rsi"][curr_idx]):
            continue

        price_prev = df["low"][prev_idx]
        price_curr = df["low"][curr_idx]
        rsi_prev = df["rsi"][prev_idx]
        rsi_curr = df["rsi"][curr_idx]

        if curr_idx - prev_idx < left:
            continue

        if price_curr < price_prev and rsi_curr > rsi_prev:
            results.append({
                "time": df["time"][curr_idx],
                "type": "Bullish",
                "rsi": round(rsi_curr, 2),
                "price": round(price_curr, 6),
            })

    return results


def is_in_time_window(ts, start_t, end_t):
    t = ts.time()
    if start_t <= end_t:
        return start_t <= t <= end_t
    return t >= start_t or t <= end_t


def scan_coin_rsi(symbol, interval, target_date, left, right, recent_right, enable_time_filter, start_t, end_t):
    try:
        df = get_klines_cached_rsi(symbol, interval, target_date.strftime("%Y-%m-%d"))
        if df is None or df.empty:
            return []
        divs = check_divergence(df, left, right, recent_right)
        matches = []
        for d in divs:
            ts = d["time"]
            if ts.date() != target_date:
                continue
            if enable_time_filter and not is_in_time_window(ts, start_t, end_t):
                continue
            matches.append({
                "Coin": symbol,
                "coin_key": normalize_coin_key(symbol),
                "Timeframe": interval,
                "Time (IST)": ts.strftime("%Y-%m-%d %H:%M"),
                "Type": d["type"],
                "RSI": d["rsi"],
                "Price": d["price"],
                "TradingView": f"https://www.tradingview.com/chart/?symbol=BINANCE:{symbol}",
            })
        return matches
    except Exception:
        return []


# ================= 3-COLUMN LAYOUT =================
left_col, center_col, right_col = st.columns([4.1, 2.0, 4.1], gap="small")

# ------------------- LEFT: AWAY FROM EMA -------------------
with left_col:
    st.subheader("📈 Away from EMA Screener")

    l1, l2, l3 = st.columns(3)
    with l1:
        exchange_label = st.selectbox("Exchange", list(EXCHANGE_OPTIONS.keys()), index=0, key="ema_ex")
        exchange_id = EXCHANGE_OPTIONS[exchange_label]
    with l2:
        ema_option = st.selectbox("EMA Period", [2, 3, 4, 5, 6, 7], index=1, key="ema_period")
    with l3:
        top_coins_count = st.selectbox("Top Coins", [50, 100, 200, 400, 500, 600, 700], index=1, key="ema_coins")

    l4, l5, l6 = st.columns(3)
    with l4:
        tf_option = st.selectbox("Timeframe", ["5m", "15m", "30m", "1h", "2h", "4h", "1d"], index=1, key="ema_tf")
    with l5:
        breakout_option = st.selectbox("Breakout Type", ["Close Breakout", "High/Low Breakout"], key="ema_bo")
    with l6:
        skip_htf_dist = st.checkbox("⚡ Turbo (Skip 1h/4h)", value=False, key="ema_turbo")

    vol_mode = st.selectbox(
        "Volume / BB Filter",
        [
            "Breakout Vol vs Away Vol",
            "Away Candle Vol vs Previous Candles (Higher)",
            "Away Candle Vol vs Previous Candles (Lower)",
            "Breakout Candle Vol vs Previous Candles",
            "Away from Bollinger Band",
        ],
        key="ema_vol_mode",
    )

    vol_condition = None
    vol_lookback = 0
    if vol_mode == "Breakout Vol vs Away Vol":
        vol_condition = st.selectbox(
            "Volume Condition",
            ["Higher Volume (Breakout Vol > Away Vol)", "Lower Volume (Breakout Vol < Away Vol)"],
            key="ema_vol_cond",
        )
    elif "Away Candle Vol vs Previous Candles" in vol_mode:
        vol_lookback = st.selectbox("Lookback (N)", LOOKBACK_OPTIONS_AWAY, index=3, key="ema_lb_away")
    elif vol_mode == "Breakout Candle Vol vs Previous Candles":
        vol_lookback = st.selectbox("Lookback (N)", LOOKBACK_OPTIONS_BREAKOUT, index=2, key="ema_lb_bo")

    enable_date = st.checkbox("Enable Date & Time Filter (IST)", key="ema_enable_date")
    start_datetime, end_datetime, selected_date = None, None, datetime.now(IST).date()
    if enable_date:
        d1, d2, d3 = st.columns(3)
        with d1:
            selected_date = st.date_input("Date", datetime.now(IST), key="ema_date")
        enable_time = st.checkbox("Specify Time Range", value=True, key="ema_enable_time")
        if enable_time:
            with d2:
                start_time_val = st.time_input("Start (IST)", time(13, 0), key="ema_start_t")
            with d3:
                end_time_val = st.time_input("End (IST)", time(18, 0), key="ema_end_t")
            start_datetime = IST.localize(datetime.combine(selected_date, start_time_val))
            end_datetime = IST.localize(datetime.combine(selected_date, end_time_val))
        else:
            start_datetime = IST.localize(datetime.combine(selected_date, time(0, 0))) - timedelta(minutes=5)
            end_datetime = IST.localize(datetime.combine(selected_date, time(23, 59))) + timedelta(minutes=5)

    if st.button("🚀 Scan EMA Away", type="primary", use_container_width=True, key="btn_scan_ema"):
        if enable_date:
            days_ago = max(0, (datetime.now(IST).date() - selected_date).days)
            tf_candles_per_day = {"5m": 288, "15m": 96, "30m": 48, "1h": 24, "2h": 12, "4h": 6, "1d": 1}.get(tf_option, 24)
            needed_candles = (days_ago * tf_candles_per_day) + vol_lookback + 200
            candle_limit = max(1500, min(5000, needed_candles))
        else:
            candle_limit = max(300, vol_lookback + 100)

        symbols = get_top_exchange_symbols(exchange_id, top_coins_count)
        results, errors = [], []
        progress_bar = st.progress(0)
        status_text = st.empty()
        total_symbols = len(symbols)
        completed = 0
        max_workers = 16 if exchange_id in ("binance", "okx") else 12

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_symbol = {
                executor.submit(
                    process_single_symbol,
                    exchange_id,
                    symbol,
                    tf_option,
                    ema_option,
                    breakout_option,
                    vol_mode,
                    vol_condition,
                    vol_lookback,
                    enable_date,
                    start_datetime,
                    end_datetime,
                    candle_limit,
                    skip_htf_dist,
                ): symbol
                for symbol in symbols
            }
            for future in as_completed(future_to_symbol):
                symbol = future_to_symbol[future]
                completed += 1
                status_text.text(f"EMA Scanning ({completed}/{total_symbols}): {symbol}")
                progress_bar.progress(completed / total_symbols)
                try:
                    res, err = future.result()
                    if res:
                        results.extend(res)
                    if err:
                        errors.append(err)
                except Exception as e:
                    errors.append(f"{symbol}: {str(e)[:120]}")

        progress_bar.empty()
        status_text.empty()

        st.session_state.ema_exchange_label = exchange_label
        st.session_state.ema_error = (
            f"{exchange_label} API error ({errors[0]}). Try Bybit/OKX if blocked."
            if errors and len(errors) >= max(5, total_symbols // 2)
            else None
        )

        if results:
            res_df = pd.DataFrame(results)
            cols = [
                "Symbol", "Type", "Away Candle Time (IST)", "Away Price (High/Low)", "Away Vol",
                "1h 51 EMA Dist", "4h 51 EMA Dist", "4h 101 EMA Dist",
                "Breakout Candle Time (IST)", "Breakout Offset", "Breakout Close", "Breakout Vol",
            ]
            final_df = res_df[cols]

            red_mask = res_df["is_away_above"].fillna(False) & res_df["Type"].str.contains("Bearish", na=False)
            green_mask = res_df["is_away_below"].fillna(False) & res_df["Type"].str.contains("Bullish", na=False)

            def get_result_counts(group):
                if group.empty:
                    return (0, 0, 0, 0, 0)
                coins = group.groupby("coin_name")[[
                    "large_breakout_candle",
                    "double_large_breakout_candle",
                    "very_large_breakout_candle",
                    "very_large_double_star_breakout_candle",
                ]].any()
                is_double_star = coins["double_large_breakout_candle"]
                is_very_large = coins["very_large_breakout_candle"]
                is_very_large_double_star = coins["very_large_double_star_breakout_candle"]
                is_star = coins["large_breakout_candle"]
                return (
                    len(coins),
                    int((is_star & ~is_double_star).sum()),
                    int((is_double_star & ~is_very_large).sum()),
                    int((is_very_large & ~is_very_large_double_star).sum()),
                    int(is_very_large_double_star.sum()),
                )

            st.session_state.ema_res_df = res_df
            st.session_state.ema_final_df = final_df
            st.session_state.ema_counts = (
                get_result_counts(res_df.loc[red_mask]),
                get_result_counts(res_df.loc[green_mask]),
            )
        else:
            st.session_state.ema_res_df = pd.DataFrame()
            st.session_state.ema_final_df = pd.DataFrame()
            st.session_state.ema_counts = None

    if st.session_state.ema_error:
        st.error(st.session_state.ema_error)

    if st.session_state.ema_final_df is not None:
        if not st.session_state.ema_final_df.empty:
            (red_c, green_c) = st.session_state.ema_counts
            red_total, red_star, red_double_star, red_very_large, red_very_large_double = red_c
            green_total, green_star, green_double_star, green_very_large, green_very_large_double = green_c
            st.success(f"{len(st.session_state.ema_final_df)} setups ({st.session_state.ema_exchange_label})")
            st.markdown(
                f'<div style="color:#dc2626;font-weight:700;font-size:12px">Red: {red_total} | ⭐ {red_star} | ⭐⭐ {red_double_star} | (2)⭐ {red_very_large} | (2)⭐⭐ {red_very_large_double}</div>'
                f'<div style="color:#16803c;font-weight:700;font-size:12px">Green: {green_total} | ⭐ {green_star} | ⭐⭐ {green_double_star} | (2)⭐ {green_very_large} | (2)⭐⭐ {green_very_large_double}</div>',
                unsafe_allow_html=True,
            )
            styled_results = st.session_state.ema_final_df.style.apply(style_breakout_symbol, axis=1)
            st.dataframe(styled_results, use_container_width=True, height=460)
        else:
            st.warning("EMA Away screener ma koi coin scan nathi thayu.")


# ------------------- RIGHT: RSI DIVERGENCE -------------------
with right_col:
    st.subheader("🔥 RSI Divergence Screener")

    r1, r2, r3 = st.columns(3)
    with r1:
        rsi_date = st.date_input("Date (IST)", key="rsi_date")
    with r2:
        rsi_coin_limit = st.selectbox("Coins", [50, 100, 200, 300, 400, 600], index=1, key="rsi_coins")
    with r3:
        rsi_tf = st.selectbox("Timeframe", ["15m", "30m", "1h", "2h", "3h", "4h", "1d"], index=0, key="rsi_tf")

    r4, r5 = st.columns(2)
    with r4:
        sensitivity = st.selectbox(
            "Sensitivity",
            ["High (more signals)", "Medium (balanced)", "Low (strong signals only)"],
            index=1,
            key="rsi_sens",
        )
        sensitivity_map = {
            "High (more signals)": (3, 3),
            "Medium (balanced)": (5, 5),
            "Low (strong signals only)": (8, 8),
        }
        pivot_left, pivot_right = sensitivity_map[sensitivity]
    with r5:
        confirmation = st.selectbox("Confirmation Bars", [0, 1, 2], index=2, key="rsi_conf")

    rt1, rt2, rt3 = st.columns([1, 1, 1.3])
    with rt1:
        rsi_start_time = st.time_input("Start (IST)", value=time(13, 0), step=900, key="rsi_start_t")
    with rt2:
        rsi_end_time = st.time_input("End (IST)", value=time(18, 0), step=900, key="rsi_end_t")
    with rt3:
        rsi_use_time_filter = st.checkbox("Filter Time Range", value=True, key="rsi_time_chk")

    if st.button("🔍 Scan RSI Div", type="primary", use_container_width=True, key="btn_scan_rsi"):
        coins = get_top_coins_binance_rsi(rsi_coin_limit)
        if coins:
            results = []
            progress_bar = st.progress(0)
            status_text = st.empty()
            completed = 0
            total = len(coins)

            with ThreadPoolExecutor(max_workers=24) as executor:
                futures = {
                    executor.submit(
                        scan_coin_rsi,
                        coin,
                        rsi_tf,
                        rsi_date,
                        pivot_left,
                        pivot_right,
                        confirmation,
                        rsi_use_time_filter,
                        rsi_start_time,
                        rsi_end_time,
                    ): coin
                    for coin in coins
                }
                for future in as_completed(futures):
                    completed += 1
                    progress_bar.progress(completed / total)
                    status_text.text(f"RSI Scanning... {completed}/{total}")
                    res = future.result()
                    if res:
                        results.extend(res)

            progress_bar.empty()
            status_text.empty()

            st.session_state.rsi_meta = (rsi_date, rsi_tf, rsi_start_time, rsi_end_time, rsi_use_time_filter)
            if results:
                st.session_state.rsi_df_res = pd.DataFrame(results).sort_values("Time (IST)", ascending=False)
            else:
                st.session_state.rsi_df_res = pd.DataFrame()

    if st.session_state.rsi_df_res is not None:
        df_res = st.session_state.rsi_df_res
        if not df_res.empty:
            bull = df_res[df_res["Type"] == "Bullish"]
            bear = df_res[df_res["Type"] == "Bearish"]
            r_date, r_tf, r_st, r_et, r_use = st.session_state.rsi_meta or (rsi_date, rsi_tf, rsi_start_time, rsi_end_time, rsi_use_time_filter)
            range_lbl = f" ({r_st.strftime('%H:%M')}-{r_et.strftime('%H:%M')})" if r_use else ""
            st.success(f"{len(df_res)} found{range_lbl} — 🟢 {len(bull)} | 🔴 {len(bear)}")

            disp_cols = ["Coin", "Timeframe", "Time (IST)", "Type", "RSI", "Price", "TradingView"]
            tab1, tab2, tab3 = st.tabs(["All", "🟢 Bullish", "🔴 Bearish"])
            with tab1:
                st.dataframe(
                    df_res[disp_cols],
                    column_config={"TradingView": st.column_config.LinkColumn("TradingView")},
                    use_container_width=True,
                    hide_index=True,
                    height=420,
                )
            with tab2:
                if not bull.empty:
                    st.dataframe(
                        bull[disp_cols],
                        column_config={"TradingView": st.column_config.LinkColumn("TradingView")},
                        use_container_width=True,
                        hide_index=True,
                        height=420,
                    )
                else:
                    st.info("No bullish divergences.")
            with tab3:
                if not bear.empty:
                    st.dataframe(
                        bear[disp_cols],
                        column_config={"TradingView": st.column_config.LinkColumn("TradingView")},
                        use_container_width=True,
                        hide_index=True,
                        height=420,
                    )
                else:
                    st.info("No bearish divergences.")
        else:
            st.warning("RSI Divergence screener ma koi coin scan nathi thayu.")


# ------------------- CENTER: COMMON BUTTON & COLORED LIST -------------------
with center_col:
    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)
    st.markdown("### 🎯 Common")
    if st.button("Common", type="secondary", use_container_width=True, key="btn_common"):
        st.session_state.common_triggered = True

    ema_df = st.session_state.ema_res_df
    rsi_df = st.session_state.rsi_df_res

    if st.session_state.common_triggered:
        if ema_df is None or ema_df.empty or rsi_df is None or rsi_df.empty:
            st.info("Banne screeners scan thai gaya pachi Common click karo.")
        else:
            ema_keys = set(ema_df["coin_key"].dropna().unique())
            rsi_keys = set(rsi_df["coin_key"].dropna().unique())
            common_keys = sorted(ema_keys & rsi_keys)

            if not common_keys:
                st.warning("Koi common coin nathi.")
            else:
                common_rows = []
                for key in common_keys:
                    e_sub = ema_df[ema_df["coin_key"] == key]
                    r_sub = rsi_df[rsi_df["coin_key"] == key]

                    colors = set(e_sub["ema_color"].dropna().unique()) - {"Neutral"}
                    if colors == {"Green"}:
                        color_mode = "Green"
                    elif colors == {"Red"}:
                        color_mode = "Red"
                    elif len(colors) > 1:
                        color_mode = "Mixed"
                    else:
                        color_mode = "Neutral"

                    rsi_types = ", ".join(sorted(r_sub["Type"].dropna().unique()))
                    ema_times = ", ".join(dict.fromkeys(e_sub["Away Candle Time (IST)"].dropna().astype(str)))
                    rsi_times = ", ".join(dict.fromkeys(r_sub["Time (IST)"].dropna().astype(str)))
                    display_coin = str(r_sub["Coin"].iloc[0])

                    common_rows.append({
                        "Coin": display_coin,
                        "RSI Type": rsi_types,
                        "EMA Time (IST)": ema_times,
                        "RSI Time (IST)": rsi_times,
                        "_color": color_mode,
                    })

                common_df = pd.DataFrame(common_rows)
                st.success(f"{len(common_df)} Common")

                def style_common_coin(row):
                    styles = [""] * len(row)
                    col_idx = row.index.get_loc("Coin")
                    mode = common_df.loc[row.name, "_color"]
                    if mode == "Green":
                        styles[col_idx] = "color: #16803c; font-weight: bold;"
                    elif mode == "Red":
                        styles[col_idx] = "color: #dc2626; font-weight: bold;"
                    elif mode == "Mixed":
                        styles[col_idx] = "color: #d97706; font-weight: bold;"
                    return styles

                display_cols = ["Coin", "RSI Type", "EMA Time (IST)", "RSI Time (IST)"]
                styled_common = common_df[display_cols].style.apply(style_common_coin, axis=1)
                st.dataframe(
                    styled_common,
                    use_container_width=True,
                    hide_index=True,
                    height=520,
                )
