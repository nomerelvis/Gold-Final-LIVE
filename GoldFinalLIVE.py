"""
Live GLD options-imbalance signal using FREE data (yfinance). Run once a day AFTER the US close.

Same rules as the QuantConnect strategy:
  call/put dollar-delta imbalance (|delta| >= DELTA_MIN) + IV percentile + call-put skew filter.
yfinance has no greeks, so delta is computed with Black-Scholes from each contract's IV.

Setup:   pip install yfinance numpy pandas
Run:     python live_signal.py
Email:   set SMTP_APP_PASSWORD (a Gmail "App Password") in your environment. Optional.
History: the script saves one snapshot per day in signal_state.json. The IV percentile needs
         MIN_IV_DAYS saved days, so the first signal appears after ~20 trading days of daily runs.
"""
import json
import math
import os
import smtplib
import ssl
from email.message import EmailMessage
from datetime import date
from pathlib import Path

import numpy as np
import yfinance as yf

# ============================ SETTINGS ============================
UNDERLYING = "GLD"
DELTA_MIN = 0.3
IV_LOOKBACK = 60
IV_HIGH_PCT = 0.5
IV_RULE = "high_breakout"      # or "low_breakout"
X_MODE = "change"              # or "level"
X_LOOKBACK = 60
USE_SKEW_FILTER = True         # skew = call IV - put IV; buys need skew > 0, sells skew < 0
MIN_IV_DAYS = 20               # saved days needed before a signal is produced
MAX_DTE = 45                   # use expiries up to this many days out
STRIKES_AROUND = 15            # strikes each side of at-the-money
RISK_FREE = 0.04               # used only for Black-Scholes delta
VOL_DECAY = 0.94               # EWMA volatility for the stop distance
STOP_SD = 3.0
RISK_REWARD = 2.0
STATE_FILE = Path("signal_state.json")

# --- XAUUSD (gold spot) levels ---
SHOW_XAUUSD = True             # also print entry/stop/target in gold-per-ounce terms
XAU_PRICE_OVERRIDE = None      # type your broker's current XAUUSD price here (e.g. 4124.20) to use it instead of Yahoo's
XAU_TICKERS = ("XAUUSD=X", "GC=F")   # Yahoo spot gold first, then gold futures as a fallback (futures can differ a little)

ALERT_EMAIL = "elviskanyugi1@gmail.com"
SMTP_USER = os.getenv("SMTP_USER", ALERT_EMAIL)
SMTP_PASS = os.getenv("SMTP_APP_PASSWORD")   # never hard-code this
# ==================================================================


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_delta(spot, strike, t_years, sigma, is_call):
    d1 = (math.log(spot / strike) + (RISK_FREE + 0.5 * sigma ** 2) * t_years) / (sigma * math.sqrt(t_years))
    return norm_cdf(d1) if is_call else norm_cdf(d1) - 1.0


def decide_direction(sig, iv_pct, skew):
    if sig == 0:
        return 0
    imbalance_dir = 1 if sig > 0 else -1
    high_iv = iv_pct >= IV_HIGH_PCT
    breakout = high_iv if IV_RULE == "high_breakout" else (not high_iv)
    direction = imbalance_dir if breakout else -imbalance_dir
    if USE_SKEW_FILTER:
        if direction > 0 and not skew > 0:
            return 0
        if direction < 0 and not skew < 0:
            return 0
    return direction


def fetch_snapshot():
    """Returns (snapshot date, spot, p_call, p_put, iv_level, skew, closes)."""
    tk = yf.Ticker(UNDERLYING)
    closes = tk.history(period="6mo")["Close"].dropna()
    if closes.empty:
        raise SystemExit("No price data returned. Try again later.")
    spot = float(closes.iloc[-1])
    snap_date = closes.index[-1].date()

    p_call = p_put = 0.0
    iv_cs = iv_cw = iv_ps = iv_pw = 0.0
    n_used = 0
    for exp in tk.options:
        dte = (date.fromisoformat(exp) - snap_date).days
        if dte < 0 or dte > MAX_DTE:
            continue
        t_years = max(dte, 0.5) / 365.0
        chain = tk.option_chain(exp)
        for df, is_call in ((chain.calls, True), (chain.puts, False)):
            if df.empty:
                continue
            strikes = sorted(df["strike"].unique())
            i = int(np.argmin([abs(k - spot) for k in strikes]))
            keep = set(strikes[max(0, i - STRIKES_AROUND): i + STRIKES_AROUND + 1])
            for row in df.itertuples():
                if row.strike not in keep:
                    continue
                oi = row.openInterest if row.openInterest == row.openInterest else 0
                if not oi or oi <= 0:
                    oi = row.volume if row.volume == row.volume and row.volume else 0
                iv = row.impliedVolatility
                if oi <= 0 or not iv == iv or iv < 0.01:
                    continue
                delta = bs_delta(spot, float(row.strike), t_years, float(iv), is_call)
                if abs(delta) < DELTA_MIN:
                    continue
                n_used += 1
                dollar_delta = delta * float(oi) * 100 * spot
                if is_call:
                    p_call += dollar_delta
                    iv_cs += float(iv) * oi
                    iv_cw += oi
                else:
                    p_put += dollar_delta
                    iv_ps += float(iv) * oi
                    iv_pw += oi
    if n_used == 0:
        raise SystemExit("No usable option contracts (Yahoo data empty or market data not updated yet).")
    iv_w = iv_cw + iv_pw
    iv_level = (iv_cs + iv_ps) / iv_w
    skew = (iv_cs / iv_cw - iv_ps / iv_pw) if iv_cw > 0 and iv_pw > 0 else float("nan")
    return snap_date, spot, p_call, p_put, iv_level, skew, closes


def stop_fraction(closes):
    var = None
    for r in closes.pct_change().dropna().tail(60):
        var = r * r if var is None else VOL_DECAY * var + (1 - VOL_DECAY) * r * r
    return max(STOP_SD * var ** 0.5, 0.003) if var else 0.01


def fetch_xau_price():
    """Latest gold price per ounce: your override if set, else Yahoo. Returns (price, source) or (None, reason)."""
    if XAU_PRICE_OVERRIDE:
        return float(XAU_PRICE_OVERRIDE), "your override"
    for ticker in XAU_TICKERS:
        try:
            h = yf.Ticker(ticker).history(period="5d")["Close"].dropna()
            if not h.empty:
                return float(h.iloc[-1]), ticker
        except Exception:
            continue
    return None, "Yahoo gold price unavailable"


def load_state():
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text())
    return {"days": {}, "signals": {}}


def send_email(subject, body):
    if not SMTP_PASS:
        print("(email skipped: SMTP_APP_PASSWORD not set)")
        return
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = SMTP_USER, ALERT_EMAIL, subject
    msg.set_content(body)
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context()) as s:
        s.login(SMTP_USER, SMTP_PASS)
        s.send_message(msg)
    print("Email sent to", ALERT_EMAIL)


def main():
    snap_date, spot, p_call, p_put, iv_level, skew, closes = fetch_snapshot()
    day = snap_date.isoformat()
    state = load_state()
    prior_dates = sorted(d for d in state["days"] if d < day)
    prior = [state["days"][d] for d in prior_dates]

    gross = abs(p_call) + abs(p_put)
    depth = float(np.median([p["gross"] for p in prior[-59:]] + [gross]))
    x = (p_call + p_put) / depth

    # save today's snapshot (re-running the same day just overwrites it)
    state["days"][day] = {"x": x, "iv": iv_level, "gross": gross, "spot": spot}

    print(f"{day}  {UNDERLYING} spot={spot:.2f}  imbalance x={x:.3f}  IV={iv_level:.3f}  skew={skew:.4f}")

    direction = None
    if len(prior) < MIN_IV_DAYS or not prior:
        print(f"WARM-UP: {len(prior)}/{MIN_IV_DAYS} days saved. Keep running daily; no signal yet.")
    elif USE_SKEW_FILTER and skew != skew:
        print("Skew unavailable today (one side has no IV data): no signal.")
    else:
        iv_pct = float(np.mean(np.array([p["iv"] for p in prior[-IV_LOOKBACK:]]) < iv_level))
        if X_MODE == "change":
            sig = x - prior[-1]["x"]
        else:
            sig = x - float(np.mean([p["x"] for p in prior[-X_LOOKBACK:]]))
        direction = decide_direction(sig, iv_pct, skew)
        label = {1: "BUY", -1: "SELL", 0: "FLAT"}[direction]
        stop_pct = stop_fraction(closes)
        msg = f"SIGNAL: {label}   (sig={sig:.3f}, iv_percentile={iv_pct:.2f})"
        if direction != 0:
            stop = spot * (1 - direction * stop_pct)
            target = spot * (1 + direction * RISK_REWARD * stop_pct)
            msg += f"\nGLD:    Entry ~{spot:.2f}  Stop {stop:.2f}  Target {target:.2f}  (1:{RISK_REWARD:g}, stop {stop_pct * 100:.2f}% away)"
            if SHOW_XAUUSD:
                xau, src = fetch_xau_price()
                if xau:
                    x_stop = xau * (1 - direction * stop_pct)
                    x_target = xau * (1 + direction * RISK_REWARD * stop_pct)
                    msg += (f"\nXAUUSD: Entry ~{xau:.2f}  Stop {x_stop:.2f}  Target {x_target:.2f}  "
                            f"(same % distances; price from {src}, re-check against your broker's live price)")
                else:
                    msg += f"\nXAUUSD: not shown ({src}). Set XAU_PRICE_OVERRIDE to your broker's price."
        print(msg)

        prev_days = sorted(d for d in state["signals"] if d < day)
        prev = state["signals"][prev_days[-1]] if prev_days else None
        state["signals"][day] = direction
        if prev is not None and prev != direction:
            send_email(f"{UNDERLYING} signal changed to {label}", f"{day}\n{msg}")

    STATE_FILE.write_text(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
