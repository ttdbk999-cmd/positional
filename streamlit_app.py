# streamlit_app.py - F&O LIVE SECTOR SCANNER + POSITIONAL PRIORITY (ZGL) + CHARTS
# Tabs: Live board | Positional priority | Option charts (Angel One)
# Data: Yahoo Finance, no login. No volume, no indicators.
# Market closed -> shows the last session; sidebar "Session" picks any of the last ~5 sessions.
# Rules from the 120-session research:
#   STRONG sector = median 9:15 gap >= 1.5% | BROAD = 3+ sectors gapping >= 0.5% the same way
#   CE: news sector stocks that opened INSIDE yesterday's PDL-PDH range
#   PE PICK: opened INSIDE range + fell least in 5 days vs its sector
import time
from datetime import datetime, timedelta, timezone, time as dtime
import numpy as np, pandas as pd, yfinance as yf, streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(page_title="F&O Live Sector Scanner", layout="wide")
IST = timezone(timedelta(hours=5, minutes=30))
REFRESH_SEC = 45

SECTORS = {
 "IT":        ["TCS","INFY","HCLTECH","WIPRO","TECHM","LTM","PERSISTENT","COFORGE","MPHASIS","KPITTECH","TATAELXSI","OFSS","SAGILITY"],
 "PVT_BANK":  ["HDFCBANK","ICICIBANK","AXISBANK","KOTAKBANK","INDUSINDBK","IDFCFIRSTB","FEDERALBNK","BANDHANBNK","AUBANK","RBLBANK","YESBANK","CUB","KARURVYSYA","UJJIVANSFB"],
 "PSU_BANK":  ["SBIN","BANKBARODA","PNB","CANBK","UNIONBANK","BANKINDIA","INDIANB","MAHABANK"],
 "NBFC":      ["BAJFINANCE","BAJAJFINSV","SHRIRAMFIN","CHOLAFIN","MUTHOOTFIN","LICHSGFIN","PFC","RECLTD","IRFC","ABCAPITAL","LTF","MANAPPURAM","PNBHOUSING","SBICARD","JIOFIN"],
 "INSURANCE": ["HDFCLIFE","SBILIFE","ICICIGI","ICICILIFE","LICI","MFSL"],
 "CAP_MKT":   ["BSE","MCX","CDSL","ANGELONE","KFINTECH","HDFCAMC","NAM-INDIA","360ONE","CAMS","MOTILALOFS","ANANDRATHI"],
 "METAL":     ["TATASTEEL","JSWSTEEL","HINDALCO","VEDL","SAIL","JINDALSTEL","NMDC","NATIONALUM","HINDZINC","APLAPOLLO","COALINDIA"],
 "AUTO":      ["MARUTI","M&M","BAJAJ-AUTO","EICHERMOT","HEROMOTOCO","TVSMOTOR","ASHOKLEY","TMPV","HYUNDAI","FORCEMOT","ATHERENERG","BHARATFORG","TIINDIA","BOSCHLTD","MOTHERSON","SONACOMS","UNOMINDA"],
 "PHARMA":    ["SUNPHARMA","DRREDDY","CIPLA","DIVISLAB","LUPIN","AUROPHARMA","GLENMARK","ZYDUSLIFE","BIOCON","TORNTPHARM","ALKEM","MANKIND","LAURUSLABS","MAXHEALTH","APOLLOHOSP","FORTIS"],
 "FMCG":      ["HINDUNILVR","ITC","NESTLEIND","BRITANNIA","DABUR","TATACONSUM","GODREJCP","MARICO","COLPAL","PATANJALI","VBL","UNITDSPR","RADICO","GODFRYPHLP","JUBLFOOD"],
 "OIL_GAS":   ["RELIANCE","ONGC","BPCL","IOC","GAIL","OIL","HINDPETRO","PETRONET"],
 "POWER":     ["NTPC","POWERGRID","TATAPOWER","ADANIGREEN","JSWENERGY","NHPC","ADANIPOWER","ADANIENSOL","SUZLON","INOXWIND","WAAREEENER","PREMIERENE"],
 "DEFENCE":   ["HAL","BEL","BDL","MAZDOCK","COCHINSHIP","SOLARINDS","DATAPATTNS"],
 "CAP_GOODS": ["ABB","SIEMENS","CGPOWER","BHEL","CUMMINSIND","POWERINDIA","GVT&D","KEI","POLYCAB","APARINDS","ENRIN","KAYNES","PGEL","SYRMA"],
 "REALTY":    ["DLF","LODHA","GODREJPROP","PRESTIGE","OBEROIRLTY","PHOENIXLTD"],
 "INFRA_CEM": ["LT","ULTRACEMCO","AMBUJACEM","SHREECEM","GRASIM","ADANIPORTS","ADANIENT","GMRAIRPORT","CONCOR","RVNL","NBCC"],
 "TELECOM":   ["BHARTIARTL","INDUSTOWER","IDEA"],
 "CONSUMER":  ["TITAN","TRENT","ASIANPAINT","DMART","HAVELLS","VOLTAS","DIXON","BLUESTARCO","CROMPTON","AMBER","KALYANKJIL","PAGEIND","VMM","INDHOTEL","ASTRAL","SUPREMEIND"],
 "CHEM":      ["SRF","PIIND","UPL","COROMANDEL","NAVINFLUOR","PIDILITIND","ACUTAAS"],
 "INTERNET":  ["ETERNAL","SWIGGY","NYKAA","PAYTM","POLICYBZR","NAUKRI","DELHIVERY","INDIGO"],
}
SYM2SEC = {s: k for k, v in SECTORS.items() for s in v}
TICKERS = [s + ".NS" for s in SYM2SEC]

def today_ist():
    return datetime.now(IST).date()

def frame(raw, t):
    try:
        d = raw[t][["Open", "High", "Low", "Close"]].dropna()
        return d if len(d) else None
    except Exception:
        return None

@st.cache_data(ttl=3600, show_spinner=False)
def load_daily(day_key):
    return yf.download(TICKERS, period="14mo", interval="1d", group_by="ticker",
                       auto_adjust=False, threads=True, progress=False)

def base_for(daily, session_day):
    """previous completed day (before session_day): high/low/close + 5-day return"""
    base, prev_day = {}, None
    for t in TICKERS:
        d = frame(daily, t)
        if d is None: continue
        d = d[[ix.date() < session_day for ix in d.index]]
        if len(d) < 6: continue
        p = d.iloc[-1]
        base[t[:-3]] = {"pdh": float(p.High), "pdl": float(p.Low), "pdc": float(p.Close),
                        "r5": float((p.Close / d.Close.iloc[-6] - 1) * 100)}
        prev_day = d.index[-1].date()
    return base, str(prev_day)

@st.cache_data(ttl=REFRESH_SEC - 5, show_spinner=False)
def load_live(minute_key):
    return yf.download(TICKERS + ["^NSEI"], period="5d", interval="1m", group_by="ticker",
                       auto_adjust=False, threads=True, progress=False)

def session_days(raw):
    d = frame(raw, "^NSEI")
    if d is None:
        for t in TICKERS[:20]:
            d = frame(raw, t)
            if d is not None: break
    if d is None: return []
    return sorted({ix.tz_convert(IST).date() for ix in d.index}, reverse=True)

def vol_now(raw, t, sday):
    """shares traded today so far (lakhs) and RVOL = today's volume till now / average of previous days till the same time"""
    try:
        v = raw[t]["Volume"].dropna()
    except Exception:
        return None, None
    v.index = v.index.tz_convert(IST)
    dates = pd.Index([ix.date() for ix in v.index]); tod = pd.Index([ix.time() for ix in v.index])
    td = v[dates == sday]
    if td.empty: return None, None
    cut = td.index[-1].time()
    prev = [float(v[(dates == dd) & (tod <= cut)].sum()) for dd in sorted(set(dates)) if dd < sday]
    prev = [x for x in prev[-4:] if x > 0]
    cur = float(td.sum())
    return round(cur / 1e5, 1), (round(cur / np.mean(prev), 2) if prev else None)

def build(pick):
    raw = load_live(str(int(time.time()) // REFRESH_SEC))
    days = session_days(raw)
    if not days:
        return pd.DataFrame(), None, None, None, []
    sday = days[0] if pick in (None, "Latest") else datetime.strptime(pick, "%d-%b-%Y").date()
    base, prev_day = base_for(load_daily(str(today_ist())), sday)
    rows = []
    for t in TICKERS:
        s = t[:-3]; b = base.get(s); d = frame(raw, t)
        if b is None or d is None: continue
        d = d[[ix.tz_convert(IST).date() == sday for ix in d.index]]
        if d.empty: continue
        o, ltp = float(d.Open.iloc[0]), float(d.Close.iloc[-1])
        sh, rv = vol_now(raw, t, sday)
        rows.append({"Stock": s, "Sector": SYM2SEC[s], "LTP": round(ltp, 2), "Shares (L)": sh, "RVOL": rv,
                     "Gap %": round((o / b["pdc"] - 1) * 100, 2), "From open %": round((ltp / o - 1) * 100, 2),
                     "Day %": round((ltp / b["pdc"] - 1) * 100, 2), "Open": round(o, 2),
                     "PDH": round(b["pdh"], 2), "PDL": round(b["pdl"], 2),
                     "Inside": bool(b["pdl"] <= o <= b["pdh"]), "r5": b["r5"],
                     "Above PDH": bool(ltp > b["pdh"]), "Below PDL": bool(ltp < b["pdl"])})
    nifty = frame(raw, "^NSEI")
    if nifty is not None:
        nifty = nifty[[ix.tz_convert(IST).date() == sday for ix in nifty.index]]
    return pd.DataFrame(rows), prev_day, nifty, sday, days


# ======================= ZGL LEVELS (port of zgl.txt "Level guy": snapMyA + snapMyB) =======================
DEV_PCT, WINDOW_DAYS, CLUB_PCT, NEAR_PCT, MERGE_PCT, MAX_LEVELS = 2.0, 85, 0.6, 0.8, 0.3, 90


def _accept(cand, stamp, is_high, st, dev):
    """f_accept_pivot. st = dict(prices, stamps, highs, arch_p, arch_t, arch_h)"""
    if cand is None or not (cand > 0):
        return False
    P, T, H = st["p"], st["t"], st["h"]
    ok = False
    if not P:
        P.append(cand); T.append(stamp); H.append(is_high); ok = True
    else:
        last, last_h = P[-1], H[-1]
        if is_high == last_h:
            if (cand > last) if is_high else (cand < last):
                P[-1] = cand; T[-1] = stamp; ok = True
        else:
            rev = ((cand - last) if is_high else (last - cand)) / last * 100.0
            if rev >= dev:
                P.append(cand); T.append(stamp); H.append(is_high); ok = True
    if ok:
        st["ap"].append(cand); st["at"].append(stamp); st["ah"].append(is_high)
    return ok


def _new():
    return {"p": [], "t": [], "h": [], "ap": [], "at": [], "ah": []}


def zgl_levels(daily, tick=0.05, dev=DEV_PCT, window_days=WINDOW_DAYS, today=None):
    """daily: DataFrame of COMPLETED daily bars (index = dates) with High, Low.
    Returns sorted list of level prices (ZigZag set + pivot set)."""
    if daily is None or len(daily) < 5:
        return []
    hi = daily["High"].to_numpy(float); lo = daily["Low"].to_numpy(float)
    ts = [pd.Timestamp(x).tz_localize(None) if pd.Timestamp(x).tzinfo else pd.Timestamp(x) for x in daily.index]
    A, B = _new(), _new()
    for t in range(2, len(hi)):
        ph = hi[t - 1] if (hi[t - 1] > hi[t - 2] and hi[t - 1] >= hi[t]) else None
        pl = lo[t - 1] if (lo[t - 1] < lo[t - 2] and lo[t - 1] <= lo[t]) else None
        stamp = ts[t - 1]
        # ZigZag set: low first, high only if the low was not taken
        if not _accept(pl, stamp, False, A, dev):
            _accept(ph, stamp, True, A, dev)
        # pivot set: high then low
        _accept(ph, stamp, True, B, dev)
        _accept(pl, stamp, False, B, dev)
    last_t = ts[-1]
    snap_cut = last_t - pd.Timedelta(days=window_days)
    draw_cut = (pd.Timestamp(today) if today is not None else last_t + pd.Timedelta(days=1)) - pd.Timedelta(days=window_days)

    # ---------- ZigZag set (snap A -> f_zz_levels) ----------
    P, T = A["p"], A["t"]; n = len(P)
    recs = []
    for i in range(n):
        if T[i] >= snap_cut and i != n - 1:            # newest vertex skipped
            legL = abs(P[i] - P[i - 1]) / P[i - 1] * 100.0 if i > 0 else 0.0
            legR = abs(P[i + 1] - P[i]) / P[i] * 100.0 if i < n - 1 else legL
            recs.append((T[i], P[i], min(legL, legR)))
    recs = [r for r in recs if r[0] >= draw_cut]
    cur, sm, cnt, strg = [], [], [], []
    for _, px, leg in recs:
        found = -1
        for j, c in enumerate(cur):
            if abs(px - c) <= max(tick * 0.5, abs(c) * CLUB_PCT / 100.0):
                found = j; break
        if found == -1:
            cur.append(px); sm.append(px); cnt.append(1); strg.append(leg)
        else:
            cur[found] = px; sm[found] += px; cnt[found] += 1; strg[found] = max(strg[found], leg)
    zz = []
    cn = len(cur)
    for k in range(cn):
        g = cn - 1 - k
        mg = sm[g] / cnt[g]
        weak = False
        for d in range(cn):
            md = sm[d] / cnt[d]
            if NEAR_PCT > 0 and d != g and strg[d] > strg[g] and abs(mg - md) <= md * NEAR_PCT / 100.0:
                weak = True; break
        if not weak:
            zz.append(mg)
    zz = zz[:MAX_LEVELS]

    # ---------- pivot set (snap B -> f_light_levels) ----------
    recB = [(t, p, h) for t, p, h in zip(B["at"], B["ap"], B["ah"]) if t >= snap_cut and t >= draw_cut]
    piv = []
    for want_high in (True, False):
        anc, sel = [], []
        for t, px, h in reversed(recB):                 # newest first
            if h != want_high: continue
            found = -1
            for j, a in enumerate(anc):
                if abs(px - a) <= max(tick * 0.5, abs(a) * MERGE_PCT / 100.0):
                    found = j; break
            if found == -1:
                anc.append(px); sel.append(px)
            elif (want_high and px > sel[found]) or (not want_high and px < sel[found]):
                sel[found] = px
        piv += sel
    return sorted({round(float(x), 2) for x in zz + piv})


def room_to_next(levels, price, side):
    """% distance to the next ZGL level in the trade direction (None = open sky)"""
    if side == "CE":
        up = [x for x in levels if x > price * 1.001]
        return (min(up), (min(up) / price - 1) * 100) if up else (None, None)
    dn = [x for x in levels if x < price * 0.999]
    return (max(dn), (1 - max(dn) / price) * 100) if dn else (None, None)


# ======================= INDICATORS =======================
def sma(s, n): return s.rolling(n).mean()
def ema(s, n): return s.ewm(span=n, adjust=False).mean()
def rsi(s, n):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))
def supertrend(df, n=7, mult=3.0):
    """returns (line, direction +1 up / -1 down) - standard Supertrend with Wilder ATR"""
    h, l, c = df["High"].to_numpy(float), df["Low"].to_numpy(float), df["Close"].to_numpy(float)
    tr = np.maximum(h - l, np.maximum(abs(h - np.r_[np.nan, c[:-1]]), abs(l - np.r_[np.nan, c[:-1]])))
    tr[0] = h[0] - l[0]
    atr = pd.Series(tr).ewm(alpha=1 / n, adjust=False).mean().to_numpy()
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * atr, hl2 - mult * atr
    fub, flb = ub.copy(), lb.copy()
    dirn = np.ones(len(c)); line = np.full(len(c), np.nan)
    for i in range(1, len(c)):
        fub[i] = ub[i] if (ub[i] < fub[i - 1] or c[i - 1] > fub[i - 1]) else fub[i - 1]
        flb[i] = lb[i] if (lb[i] > flb[i - 1] or c[i - 1] < flb[i - 1]) else flb[i - 1]
        if dirn[i - 1] == 1:
            dirn[i] = -1 if c[i] < flb[i] else 1
        else:
            dirn[i] = 1 if c[i] > fub[i] else -1
        line[i] = flb[i] if dirn[i] == 1 else fub[i]
    return pd.Series(line, index=df.index), pd.Series(dirn, index=df.index)

# ======================= POSITIONAL PRIORITY (POSITIONAL_PRIORITY_ZGL.txt) =======================
# Yahoo gives daily price + volume only. Available parts = 70 of the 100 points:
#   Daily trend & indicators 25 | Sector strength 1/3/5/10d 20 | Daily & multi-session volume 15 | Room to next ZGL 10
# NOT available from Yahoo (shown as n/a, not scored): 1-hour option RSI(5) 15 | Futures price & OI 10 | Option spread 5
# Score % = points / 70 x 100, then the file's classes: 85+ HIGH, 70-84 STRENGTHENING, 55-69 WATCH, <55 LOW
AVAILABLE_MAX = 70
def classify(pct):
    if pct is None or np.isnan(pct): return "WAIT"
    return "HIGH PRIORITY" if pct >= 85 else "STRENGTHENING" if pct >= 70 else "WATCH" if pct >= 55 else "LOW PRIORITY"

@st.cache_data(ttl=300, show_spinner="Scoring 218 stocks ...")
def positional_table(day_key, live_key):
    daily = load_daily(day_key)
    today = today_ist()
    try:
        live = load_live(str(int(time.time()) // REFRESH_SEC))     # same 1m download as the live board (shared cache)
    except Exception:
        live = None
    rows, rets = [], {}
    for t in TICKERS:
        s = t[:-3]
        d = frame_v(daily, t)
        if d is None or len(d) < 60: continue
        c = d["Close"]
        rets[s] = {k: (c.iloc[-1] / c.iloc[-1 - k] - 1) * 100 for k in (1, 3, 5, 10)}
    R = pd.DataFrame(rets).T
    R["Sector"] = [SYM2SEC[x] for x in R.index]
    secmed = R.groupby("Sector")[[1, 3, 5, 10]].median()
    up_share = R.groupby("Sector")[1].apply(lambda x: (x > 0).mean() * 100)
    for t in TICKERS:
        s = t[:-3]
        d = frame_v(daily, t)
        if d is None or len(d) < 60 or s not in R.index: continue
        c = d["Close"]; v = d["Volume"]
        done = d.iloc[:-1]                                         # days before the latest session -> ZGL + PDH/PDL/PDC
        if len(done) < 30: continue
        s20, s200 = sma(c, 20), sma(c, 200)
        r6 = rsi(c, 6)
        stl, std = supertrend(d, 7, 3.0)
        last = c.iloc[-1]
        rvol = v.iloc[-1] / v.iloc[-21:-1].mean() if v.iloc[-21:-1].mean() > 0 else np.nan
        v5 = v.iloc[-5:].mean() / v.iloc[-25:-5].mean() if v.iloc[-25:-5].mean() > 0 else np.nan
        levels = zgl_levels(done, today=d.index[-1].date())
        pdh, pdl = float(done["High"].iloc[-1]), float(done["Low"].iloc[-1])
        sec = SYM2SEC[s]
        pdc = float(done["Close"].iloc[-1])
        side = "CE" if last >= pdc else "PE"                       # original GAPBOARD direction: LTP vs previous close
        sg = 1 if side == "CE" else -1
        # time-matched RVOL and today's shares from the live 1m data (same as the live board), else daily
        sh_l, rv_tm = vol_now(live, t, d.index[-1].date()) if live is not None else (None, None)
        rvol_use = rv_tm if rv_tm is not None else rvol
        shares = int(sh_l * 1e5) if sh_l is not None else int(v.iloc[-1])
        r6v = float(r6.iloc[-1])
        # --- 7 conditions (same definitions as TradePulse) ---
        c_rsi6 = r6v > 70 if side == "CE" else r6v < 30
        c_s20 = (last - s20.iloc[-1]) * sg > 0
        c_s200 = (not np.isnan(s200.iloc[-1])) and (last - s200.iloc[-1]) * sg > 0
        c_st = std.iloc[-1] == sg
        c_rvol = bool(rvol_use >= 1.2) if rvol_use == rvol_use else False
        c_sh = shares >= 50000
        # 1) daily trend & indicators (25) - TradePulse points
        if c_rsi6: rp = 7
        elif (r6v >= 62 if side == "CE" else r6v <= 38): rp = 5
        elif (r6v >= 55 if side == "CE" else r6v <= 45): rp = 3
        elif (r6v >= 50 if side == "CE" else r6v <= 50): rp = 1.5
        else: rp = 0
        p1 = min(25, rp + (6 if c_s20 else 0) + (6 if c_s200 else 0) + (6 if c_st else 0))
        # 2) sector strength 1/3/5/10 days (20)
        p2 = 0.0
        for k in (1, 3, 5, 10):
            col = secmed[k] * sg
            p2 += 2.5 if col[sec] > 0 else 0
            p2 += 2.5 if col.rank(ascending=False)[sec] <= 5 else 0
        # 3) volume (15)
        p3 = (8 if rvol_use >= 1.5 else 5 if rvol_use >= 1.2 else 2 if rvol_use >= 1.0 else 0) + \
             (7 if v5 >= 1.3 else 4 if v5 >= 1.1 else 2 if v5 >= 1.0 else 0)
        # 4) room to next ZGL level (10)
        nxt, room = room_to_next(levels, last, side)
        p4 = 10 if room is None else (10 if room >= 3 else 7 if room >= 2 else 4 if room >= 1 else 0)
        sup, sup_room = room_to_next(levels, last, "PE" if side == "CE" else "CE")   # ZGL support (CE) / resistance (PE)
        gaps = (done["Open"] / done["Close"].shift(1) - 1).abs().iloc[-20:] * 100
        pts = p1 + p2 + p3 + p4
        brk = (last > pdh) if side == "CE" else (last < pdl)
        rows.append({"Stock": s, "Sector": sec, "Side": side, "Score": None, "Class": "WAIT", "Partial /70": round(pts, 1),
                     "7-cond": None, "OR discovery": "", "Trend /25": p1, "Sector /20": p2, "Volume /15": p3, "ZGL room /10": p4,
                     "Opt RSI1h /15": None, "Fut OI /10": None, "Spread /5": None,
                     "LTP": round(float(last), 2), "Day %": round((last / pdc - 1) * 100, 2), "Next ZGL": nxt,
                     "Room %": None if room is None else round(room, 2),
                     "ZGL support": sup, "Support %": None if sup_room is None else round(sup_room, 2),
                     "PDH/PDL break": "YES" if brk else "", "PDH": round(pdh, 2), "PDL": round(pdl, 2),
                     "RSI6": round(r6v, 1), "Supertrend": "UP" if std.iloc[-1] == 1 else "DOWN",
                     "RVOL": None if rvol_use != rvol_use else round(float(rvol_use), 2), "Shares today": shares,
                     "c_rsi6": c_rsi6, "c_s20": bool(c_s20), "c_s200": bool(c_s200), "c_st": bool(c_st), "c_rvol": c_rvol, "c_sh": c_sh,
                     "Sector up %": round(float(up_share[sec]), 0),
                     "5d vs sector": round(float(R.loc[s, 5] - secmed.loc[sec, 5]), 2),
                     "Avg gap 20d %": round(float(gaps.mean()), 2), "Data day": str(d.index[-1].date())})
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("Partial /70", ascending=False).reset_index(drop=True)
    return out

def frame_v(raw, t):
    try:
        d = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna()
        return d if len(d) else None
    except Exception:
        return None

# ======================= ANGEL ONE (option data) =======================
# Login from Streamlit Secrets (Manage app -> Settings -> Secrets):
#   [angel]
#   api_key = "..."      client_code = "..."      pin = "..."      totp_secret = "..."
SCRIP_URL = "https://margincalculator.angelone.in/OpenAPI_File/files/OpenAPIScripMaster.json"
ANGEL_IV = {"1m": ("ONE_MINUTE", 4), "3m": ("THREE_MINUTE", 8), "5m": ("FIVE_MINUTE", 15), "15m": ("FIFTEEN_MINUTE", 30),
            "30m": ("THIRTY_MINUTE", 45), "1h": ("ONE_HOUR", 90), "1D": ("ONE_DAY", 365)}

import threading
_ANGEL_LOCK = threading.Lock()
_ANGEL_LAST = [0.0]
ANGEL_GAP = 0.45   # seconds between Angel data calls (Angel allows ~3/sec for candles)

def angel_call(fn, *args):
    """one Angel call at a time, spaced out; retries when Angel says 'exceeding access rate'"""
    for attempt in range(5):
        with _ANGEL_LOCK:
            wait = ANGEL_GAP - (time.time() - _ANGEL_LAST[0])
            if wait > 0: time.sleep(wait)
            try:
                return fn(*args)
            except Exception as e:
                msg = str(e).lower()
                if "rate" not in msg and "access denied" not in msg and "too many" not in msg:
                    raise
            finally:
                _ANGEL_LAST[0] = time.time()
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Angel is busy (rate limit) - try again in a minute")

def angel_ready():
    try:
        a = st.secrets["angel"]
        return all(a.get(k) for k in ("api_key", "client_code", "pin", "totp_secret"))
    except Exception:
        return False

@st.cache_resource(ttl=6 * 3600, show_spinner="Logging in to Angel One ...")
def angel_session(day_key):
    from SmartApi import SmartConnect
    import pyotp
    a = st.secrets["angel"]
    obj = SmartConnect(api_key=a["api_key"])
    r = obj.generateSession(a["client_code"], a["pin"], pyotp.TOTP(a["totp_secret"]).now())
    if not isinstance(r, dict) or not r.get("status"):
        raise RuntimeError(f"Angel login failed: {r.get('message') if isinstance(r, dict) else r}")
    return obj

@st.cache_data(ttl=12 * 3600, show_spinner="Loading Angel instrument list ...")
def scrip_master(day_key):
    import requests
    js = requests.get(SCRIP_URL, timeout=60).json()
    df = pd.DataFrame(js)
    df = df[(df.exch_seg == "NFO") & df.instrumenttype.isin(["OPTSTK", "FUTSTK"]) |
            (df.exch_seg == "NSE") & df.symbol.str.endswith("-EQ")].copy()
    df["strike"] = pd.to_numeric(df.strike, errors="coerce") / 100.0          # file stores strike x100 (paise)
    df["exp"] = pd.to_datetime(df.expiry, format="%d%b%Y", errors="coerce").dt.date
    return df[["token", "symbol", "name", "exp", "strike", "lotsize", "instrumenttype", "exch_seg"]]

def underlying_name(sym):
    return sym  # NSE F&O names match the Yahoo symbols used here

def contracts(sym, side):
    m = scrip_master(str(today_ist()))
    o = m[(m.instrumenttype == "OPTSTK") & (m.name == underlying_name(sym)) & m.symbol.str.endswith(side) &
          (m.exp >= today_ist())]
    return o.sort_values(["exp", "strike"])

def pick_expiry(exps):
    """nearest expiry; roll to the next one when 3 or fewer days are left (time decay)"""
    exps = sorted(set(exps))
    if not exps: return None
    if (exps[0] - today_ist()).days <= 3 and len(exps) > 1:
        return exps[1]
    return exps[0]

def atm_contract(sym, side, spot, expiry=None):
    o = contracts(sym, side)
    if o.empty: return None
    e = expiry or pick_expiry(o.exp)
    o = o[o.exp == e]
    return o.iloc[(o.strike - spot).abs().argsort()[:1]].iloc[0]

def eq_token(sym):
    m = scrip_master(str(today_ist()))
    r = m[(m.exch_seg == "NSE") & (m.symbol == sym + "-EQ")]
    return None if r.empty else str(r.iloc[0].token)

def fut_contract(sym):
    m = scrip_master(str(today_ist()))
    f = m[(m.instrumenttype == "FUTSTK") & (m.name == sym) & (m.exp >= today_ist())].sort_values("exp")
    return None if f.empty else f.iloc[0]

@st.cache_data(ttl=60, show_spinner=False)
def angel_candles(exchange, token, tf, days=None):
    iv, dflt = ANGEL_IV[tf]
    obj = angel_session(str(today_ist()))
    to = datetime.now(IST)
    fr = to - timedelta(days=days or dflt)
    r = angel_call(obj.getCandleData, {"exchange": exchange, "symboltoken": str(token), "interval": iv,
                           "fromdate": fr.strftime("%Y-%m-%d 09:15"), "todate": to.strftime("%Y-%m-%d %H:%M")})
    rows = (r or {}).get("data") or []
    if not rows: return pd.DataFrame()
    d = pd.DataFrame(rows, columns=["t", "Open", "High", "Low", "Close", "Volume"])
    d.index = pd.to_datetime(d.t); d = d.drop(columns="t")
    return d.astype(float)

def angel_oi_change(token):
    """futures OI change: last OI vs previous day's OI (Angel getOIData, daily)"""
    obj = angel_session(str(today_ist()))
    to = datetime.now(IST); fr = to - timedelta(days=10)
    try:
        r = angel_call(obj.getOIData, {"exchange": "NFO", "symboltoken": str(token), "interval": "ONE_DAY",
                           "fromdate": fr.strftime("%Y-%m-%d 09:15"), "todate": to.strftime("%Y-%m-%d %H:%M")})
        rows = (r or {}).get("data") or []
        vals = [float(x.get("oi", x.get("openInterest", np.nan))) if isinstance(x, dict) else float(x[-1]) for x in rows]
        vals = [v for v in vals if not np.isnan(v)]
        return (vals[-1] / vals[-2] - 1) * 100 if len(vals) >= 2 and vals[-2] > 0 else None
    except Exception:
        return None

def angel_quotes(tokens):
    """FULL market data for up to 50 NFO tokens: ltp, open, percentChange, depth"""
    obj = angel_session(str(today_ist()))
    out = {}
    for i in range(0, len(tokens), 50):
        r = angel_call(obj.getMarketData, "FULL", {"NFO": [str(t) for t in tokens[i:i + 50]]})
        for q in ((r or {}).get("data") or {}).get("fetched", []) or []:
            out[str(q.get("symbolToken"))] = q
    return out

def spread_pct(q):
    try:
        b = float(q["depth"]["buy"][0]["price"]); a = float(q["depth"]["sell"][0]["price"])
        return (a - b) / ((a + b) / 2) * 100 if a > 0 and b > 0 else None
    except Exception:
        return None

# ---------- persistent log: first recorded option premium + next-session tracking ----------
import json, os
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "positional_log.json")

def log_load():
    try:
        with open(LOG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def log_save(lg):
    try:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        cut = str(today_ist() - timedelta(days=15))                 # keep 15 days
        lg = {k: v for k, v in lg.items() if k.split("|")[0] >= cut}
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            json.dump(lg, f)
    except Exception:
        pass

TOP_N = 26                                                         # 4 chart windows: 6 + 6 + 6 + 8

@st.cache_data(ttl=300, show_spinner="Adding option RSI, futures OI and spread for the top 26 (Angel) ...")
def enrich_top(pt_records, key):
    """full 100-point score for the top 26 (by partial /70): option RSI 1h(5) 15, futures price/OI 10, option spread 5.
    Missing option contract / option candles = WAIT (critical). Missing OI or spread = 0 points."""
    picks = []
    for r in pt_records[:TOP_N]:
        c = atm_contract(r["Stock"], r["Side"], r["LTP"])
        f = fut_contract(r["Stock"])
        picks.append((r, c, f))
    tok = [str(c.token) for _, c, _ in picks if c is not None] + [str(f.token) for _, _, f in picks if f is not None]
    quotes = angel_quotes(tok) if tok else {}
    rows = []
    for r, c, f in picks:
        r = dict(r); sg = 1 if r["Side"] == "CE" else -1
        p5 = p6 = p7 = 0; rsi1h = oi = sp = None; c_opt = False; missing = []
        if c is None:
            missing.append("no option contract")
        else:
            r["Contract"] = c.symbol; r["Expiry"] = str(c.exp); r["Strike"] = c.strike; r["Lot"] = int(float(c.lotsize))
            r["Opt token"] = str(c.token)
            h1 = angel_candles("NFO", str(c.token), "1h", days=20)
            if len(h1) > 6:
                rr = rsi(h1.Close, 5)
                rsi1h = round(float(rr.iloc[-1]), 1)
                p5 = (10 if rr.iloc[-1] >= 60 else 6 if rr.iloc[-1] >= 50 else 0) + (5 if rr.iloc[-1] > rr.iloc[-2] else 0)
                c_opt = bool(rr.iloc[-1] > 70)
            else:
                missing.append("no option 1h candles")
            q = quotes.get(str(c.token), {})
            sp = spread_pct(q)
            p7 = 0 if sp is None else 5 if sp <= 1 else 3 if sp <= 2 else 1 if sp <= 4 else 0
            ltp = q.get("ltp")
            r["Option LTP"] = None if ltp is None else round(float(ltp), 2)
            if ltp is None and len(h1): r["Option LTP"] = round(float(h1.Close.iloc[-1]), 2)
        if f is not None:
            qf = quotes.get(str(f.token), {})
            pc = qf.get("percentChange")
            oi = angel_oi_change(f.token)
            if pc is not None and oi is not None:
                if float(pc) * sg > 0 and oi > 0: p6 = 10          # price with us + OI building
                elif float(pc) * sg > 0: p6 = 5                      # price with us, OI unwinding
            r["Fut %"] = pc; r["Fut OI chg %"] = None if oi is None else round(oi, 2)
        conds = [r["c_rsi6"], r["c_s20"], r["c_s200"], r["c_st"], r["c_rvol"], r["c_sh"], c_opt]
        n7 = int(sum(bool(x) for x in conds))
        r["7-cond"] = f"{n7}/7"
        r["OR discovery"] = "YES" if (n7 >= 4 or (r["c_rsi6"] and (r["c_s20"] or r["c_st"])) or
                                       (c_opt and r["c_rvol"] and r["c_sh"])) else ""
        r["Opt RSI1h /15"] = p5; r["Fut OI /10"] = p6; r["Spread /5"] = p7
        r["Opt RSI1h(5)"] = rsi1h; r["Spread %"] = None if sp is None else round(sp, 2)
        if missing:
            r["Score"] = None; r["Class"] = "WAIT"; r["Data"] = "WAIT: " + ", ".join(missing)
        else:
            tot = r["Trend /25"] + r["Sector /20"] + r["Volume /15"] + r["ZGL room /10"] + p5 + p6 + p7
            r["Score"] = round(tot, 1); r["Class"] = classify(tot); r["Data"] = "FULL 100 (Angel)"
        rows.append(r)
    return pd.DataFrame(rows)

def update_log(TOP):
    """record the first option premium when a stock first reaches STRENGTHENING/HIGH today; refresh last premium"""
    lg = log_load(); now = datetime.now(IST).strftime("%H:%M"); day = str(today_ist())
    for _, r in TOP.iterrows():
        if r.Class not in ("HIGH PRIORITY", "STRENGTHENING") or not isinstance(r.get("Contract"), str): continue
        k = f"{day}|{r.Stock}|{r.Side}"
        e = lg.get(k)
        if e is None:
            lg[k] = {"first_time": now, "contract": r.Contract, "token": r["Opt token"], "expiry": r.Expiry,
                     "strike": r.Strike, "lot": r.Lot, "first_premium": r["Option LTP"], "first_score": r.Score,
                     "first_class": r.Class, "best_class": r.Class, "spot_first": r.LTP}
        else:
            if r.Class == "HIGH PRIORITY": e["best_class"] = "HIGH PRIORITY"
        lg[k]["last_premium"] = r["Option LTP"]; lg[k]["last_time"] = now; lg[k]["last_score"] = r.Score
    log_save(lg)
    return lg

def sustained(live, sym, side):
    """sustained buying/selling: >= 4 of the last 6 five-minute candles closed in the trade direction
    AND price on the right side of today's VWAP"""
    try:
        d = live[sym + ".NS"][["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        d.index = d.index.tz_convert(IST)
        d = d[[ix.date() == d.index[-1].date() for ix in d.index]]
        if len(d) < 30: return ""
        tp = (d.High + d.Low + d.Close) / 3
        vwap = float((tp * d.Volume).sum() / max(d.Volume.sum(), 1))
        m5 = d.resample("5min").agg({"Open": "first", "Close": "last"}).dropna().iloc[-6:]
        sg = 1 if side == "CE" else -1
        n = int((((m5.Close - m5.Open) * sg) > 0).sum())
        ok = n >= 4 and (float(d.Close.iloc[-1]) - vwap) * sg > 0
        return f"{'YES' if ok else 'no'} ({n}/6, {'above' if d.Close.iloc[-1] > vwap else 'below'} VWAP)"
    except Exception:
        return ""

def voice(text):
    """spoken alert (Google TTS); falls back to a beep"""
    try:
        from gtts import gTTS
        import io
        buf = io.BytesIO(); gTTS(text, lang="en", tld="co.in").write_to_fp(buf)
        st.audio(buf.getvalue(), format="audio/mp3", autoplay=True)
    except Exception:
        import io, wave
        sr = 16000; tt = np.arange(int(sr * 0.6)) / sr
        y = (np.sin(2 * np.pi * 880 * tt) * 0.4 * 32767).astype(np.int16)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(y.tobytes())
        st.audio(buf.getvalue(), format="audio/wav", autoplay=True)

# ======================= OPTION CHART =======================
def draw_option_chart(sym, side, expiry, strike, tf, ema_n, s1, s2, rsi_n, rsi_ma, st_n, st_m, show_zgl, height=740, key=None):
    o = contracts(sym, side)
    c = o[(o.exp == expiry) & (o.strike == strike)]
    if c.empty:
        st.warning("Contract not found in Angel's instrument list."); return
    c = c.iloc[0]
    d = angel_candles("NFO", str(c.token), tf)
    if d.empty:
        st.warning("No candles from Angel for this contract / timeframe (no trades yet, or holiday)."); return
    if d.index.tz is not None: d.index = d.index.tz_convert(IST).tz_localize(None)   # show IST clock time
    cl = d.Close
    stl, std = supertrend(d, st_n, st_m)
    r = rsi(cl, rsi_n); rm = r.rolling(rsi_ma).mean()
    fmt = "%d-%b %H:%M" if tf != "1D" else "%d-%b-%y"
    x = [ix.strftime(fmt) for ix in d.index]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.74, 0.26], vertical_spacing=0.03,
                        specs=[[{"secondary_y": True}], [{"secondary_y": False}]])
    fig.add_trace(go.Candlestick(x=x, open=d.Open, high=d.High, low=d.Low, close=cl, name=c.symbol,
                                 increasing_line_color="#26a69a", decreasing_line_color="#ef5350"), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=ema(cl, ema_n), name=f"EMA {ema_n}", line=dict(color="#ff9800", width=1.6)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=sma(cl, s1), name=f"SMA {s1}", line=dict(color="#2196f3", width=1.3)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=sma(cl, s2), name=f"SMA {s2}", line=dict(color="#e040fb", width=1.6)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=stl.where(std == 1), name=f"ST {st_n},{st_m:g} up", line=dict(color="#00c853", width=1.4)), 1, 1)
    fig.add_trace(go.Scatter(x=x, y=stl.where(std == -1), name=f"ST {st_n},{st_m:g} down", line=dict(color="#d50000", width=1.4)), 1, 1)
    if show_zgl:
        tok = eq_token(sym)
        u = angel_candles("NSE", tok, tf) if tok else pd.DataFrame()
        if len(u):
            if u.index.tz is not None: u.index = u.index.tz_convert(IST).tz_localize(None)
            u = u.reindex(d.index, method="ffill")
            fig.add_trace(go.Scatter(x=x, y=u.Close, name=f"{sym} (right axis)", line=dict(color="#9e9e9e", width=1)),
                          1, 1, secondary_y=True)
            ulo, uhi = float(u.Low.min()), float(u.High.max()); pad = (uhi - ulo) * 0.15
            daily = frame_v(load_daily(str(today_ist())), sym + ".NS")
            if daily is not None:
                done = daily[[ix.date() < today_ist() for ix in daily.index]]
                lv = [v for v in zgl_levels(done, today=today_ist()) if ulo - pad <= v <= uhi + pad]
                for v in lv:
                    fig.add_trace(go.Scatter(x=[x[0], x[-1]], y=[v, v], mode="lines+text", text=["", f"ZGL {v:g}"],
                                             textposition="middle right", showlegend=False, hoverinfo="skip",
                                             line=dict(color="#c6d000", width=1)), 1, 1, secondary_y=True)
                for v, nm in ((float(done.High.iloc[-1]), "PDH"), (float(done.Low.iloc[-1]), "PDL")):
                    fig.add_trace(go.Scatter(x=[x[0], x[-1]], y=[v, v], mode="lines+text", text=[nm, ""],
                                             textposition="middle left", showlegend=False, hoverinfo="skip",
                                             line=dict(color="#ff1744", width=1, dash="dash")), 1, 1, secondary_y=True)
                fig.update_yaxes(range=[ulo - pad, uhi + pad], secondary_y=True, row=1, col=1, showgrid=False,
                                 title_text=f"{sym} price")
    fig.add_trace(go.Scatter(x=x, y=r, name=f"RSI {rsi_n}", line=dict(color="#7e57c2", width=1.3)), 2, 1)
    fig.add_trace(go.Scatter(x=x, y=rm, name=f"RSI MA {rsi_ma}", line=dict(color="#ffb300", width=1.1)), 2, 1)
    for lvl, col in ((70, "#ef9a9a"), (50, "#bdbdbd"), (30, "#a5d6a7")):
        fig.add_hline(y=lvl, line=dict(color=col, width=1, dash="dot"), row=2, col=1)
    # readable time axis: ~8 labels, time on top line, date under it when the day changes
    step = max(1, len(d) // 8); pos = list(range(0, len(d), step)); tv, tt, lastday = [], [], None
    for i in pos:
        ix = d.index[i]
        if tf == "1D":
            tv.append(x[i]); tt.append(ix.strftime("%d-%b<br>%Y") if ix.year != lastday else ix.strftime("%d-%b")); lastday = ix.year
        else:
            tv.append(x[i]); tt.append(ix.strftime("%H:%M<br>%d-%b") if ix.date() != lastday else ix.strftime("%H:%M")); lastday = ix.date()
    fig.update_xaxes(type="category", tickmode="array", tickvals=tv, ticktext=tt, tickangle=0,
                     rangeslider_visible=False, showgrid=True)
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_xaxes(showticklabels=True, row=2, col=1)
    fig.update_yaxes(range=[0, 100], row=2, col=1)
    fig.update_yaxes(title_text="option premium", row=1, col=1, secondary_y=False)
    fig.update_layout(height=height, margin=dict(l=10, r=90, t=40, b=10), legend=dict(orientation="h", y=1.05),
                      title=f"{c.symbol}  (lot {c.lotsize})  {tf}  LTP {float(cl.iloc[-1]):g}  |  last candle {d.index[-1].strftime('%d-%b %H:%M')} IST")
    st.plotly_chart(fig, width="stretch", key=key)


st.title("F&O Live Sector Scanner")
with st.sidebar:
    st.markdown("**News sectors** (from the morning brief)")
    news_ce = st.multiselect("CE sectors", list(SECTORS), key="nce")
    news_pe = st.multiselect("PE sectors", list(SECTORS), key="npe")
    pick = st.selectbox("Session", ["Latest"] + st.session_state.get("days", [])[1:], key="sess")
    st.caption("STRONG = sector median gap >= 1.5%  |  BROAD = 3+ sectors gapping >= 0.5% same way")
    st.caption("CE: prefer INSIDE (opened inside PDL-PDH)  |  PE PICK = inside + fell least in 5 days")

# ======================= EVENT TIMES (PDH/PDL cross + RSI 1m/5m/15m alignment) =======================
ALIGN_RSI, ALIGN_MA = 15, 10   # RSI 15 vs its 10-candle average, same as the charts

def _rsi_side(close, side):
    r = rsi(close, ALIGN_RSI); m = r.rolling(ALIGN_MA).mean()
    return (r > m) if side == "CE" else (r < m)

def stock_events(d1, sday, side, pdh, pdl):
    """d1 = stock 1m candles (5 days). Times are candle CLOSE times, IST. Only closed 5m/15m candles are used."""
    d1 = d1.copy(); d1.index = d1.index.tz_convert(IST)
    d1 = d1[[ix.date() <= sday for ix in d1.index]]
    c1 = d1.Close
    ok = _rsi_side(c1, side); ok.index = ok.index + pd.Timedelta(minutes=1)
    for mins in (5, 15):
        cx = c1.resample(f"{mins}min").last().dropna()
        ox = _rsi_side(cx, side).astype(float); ox.index = ox.index + pd.Timedelta(minutes=mins)
        ok = ok & (ox.reindex(ok.index, method="ffill").fillna(0) > 0)
    day = [ix.date() == sday for ix in ok.index]
    okd = ok[day]; cd = c1[[ix.date() == sday for ix in c1.index]]
    starts = okd & ~okd.shift(1, fill_value=False)
    al = [(ix, float(cd.iloc[i])) for i, ix in enumerate(okd.index) if starts.iloc[i]]
    brk = cd[cd > pdh] if side == "CE" else cd[cd < pdl]
    bt = None if brk.empty else brk.index[0] + pd.Timedelta(minutes=1)
    return {"now": bool(len(okd) and okd.iloc[-1]), "since": al[-1][0] if al and okd.iloc[-1] else None,
            "aligns": al, "brk": bt, "brk_px": None if brk.empty else float(brk.iloc[0])}

@st.cache_data(ttl=3600, show_spinner=False)
def zgl_map(day_key, sday_str):
    """ZGL levels per stock from completed daily candles before the session day"""
    sd = datetime.strptime(sday_str, "%Y-%m-%d").date()
    raw = load_daily(day_key); out = {}
    for tk in TICKERS:
        d = frame_v(raw, tk)
        if d is None: continue
        d = d[[ix.date() < sd for ix in d.index]]
        try:
            out[tk[:-3]] = zgl_levels(d, today=sd) if len(d) > 30 else []
        except Exception:
            out[tk[:-3]] = []
    return out

# ======================= 1h SMA9 WATCH (tested: 21+ hrs above 1h SMA9 + hour volume >= 1.5x its 5-day same-hour avg
#                          -> lift 1.49, median +1.02% in 3 sessions, 63% up; 218 stocks, 120 sessions) =======================
WATCH_STREAK, BUILD_STREAK, BURST_X = 21, 14, 1.5

def closed_1h(d, now):
    """keep only finished hourly candles (the 15:15 candle ends 15:30)"""
    ends = [min(ix + pd.Timedelta(hours=1), ix.normalize() + pd.Timedelta(hours=15, minutes=30)) for ix in d.index]
    return d[[e <= now for e in ends]]

@st.cache_data(ttl=3600, show_spinner="Loading 1h candles for 218 stocks from Angel (about 2 min, once an hour) ...")
def angel_1h_all(hour_key):
    """finished 1h candles (09:15 ... 15:15), last 60 days, every F&O stock - shared by the watch and IMP Observe tabs"""
    now = pd.Timestamp(datetime.now(IST)).tz_localize(None)
    out = {}
    for s in SYM2SEC:
        tok = eq_token(s)
        if not tok: continue
        try:
            d = angel_candles("NSE", tok, "1h", days=60)
        except Exception:
            continue
        if d is None or len(d) < 40: continue
        d = d.copy()
        if d.index.tz is not None: d.index = d.index.tz_convert(IST).tz_localize(None)
        d = closed_1h(d[d.index.minute == 15], now)
        if len(d) >= 40: out[s] = d
    return out

@st.cache_data(ttl=3600, show_spinner=False)
def watch_table(hour_key):
    rows = []
    for s, d in angel_1h_all(hour_key).items():
        c, v = d.Close, d.Volume
        s9 = c.rolling(9).mean(); ab = (c > s9).astype(int)
        streak = ab.groupby((ab != ab.shift()).cumsum()).cumsum() * ab
        hr = pd.Series(d.index.hour, index=d.index)
        avg5 = v.groupby(hr.values).transform(lambda x: x.shift(1).rolling(5, min_periods=3).mean())
        burst = (v / avg5.where(avg5 > 0)).replace([np.inf, -np.inf], np.nan)   # no average volume -> no burst
        last_day = d.index[-1].date()
        today = [ix.date() == last_day for ix in d.index]
        hot = (burst >= BURST_X) & (streak >= BUILD_STREAK) & pd.Series(today, index=d.index)
        st_now, b_now = int(streak.iloc[-1]), float(burst.iloc[-1]) if pd.notna(burst.iloc[-1]) else None
        if st_now < BUILD_STREAK: continue
        bt = hot[hot].index
        if st_now >= WATCH_STREAK and b_now is not None and b_now >= BURST_X: status = "BURST NOW"
        elif st_now >= WATCH_STREAK and len(bt): status = "BURST TODAY"
        elif st_now >= WATCH_STREAK: status = "WATCH"
        else: status = "BUILDING"
        first_above = streak[streak == 1].index
        rows.append({"Stock": s, "Sector": SYM2SEC[s], "Status": status, "Price": round(float(c.iloc[-1]), 2),
                     "Streak hrs": st_now, "Above since": first_above[-1].strftime("%d-%b %H:%M") if len(first_above) else "",
                     "vs SMA9 %": round(float((c.iloc[-1] / s9.iloc[-1] - 1) * 100), 2),
                     "Last hr burst": None if b_now is None else round(b_now, 2),
                     "Burst times today": ", ".join(ix.strftime("%H:%M") for ix in bt),
                     "Max burst today": round(float(burst[today].max()), 2) if burst[today].notna().any() else None,
                     "Last candle": d.index[-1].strftime("%d-%b %H:%M")})
    W = pd.DataFrame(rows)
    if W.empty: return W
    order = {"BURST NOW": 0, "BURST TODAY": 1, "WATCH": 2, "BUILDING": 3}
    W["_o"] = W.Status.map(order)
    return W.sort_values(["_o", "Max burst today", "Streak hrs"], ascending=[True, False, False]).drop(columns="_o")

# ======================= IMP OBSERVE: 1h close above SMA21 for 21+ hrs AND daily RSI(8) > 70 (checked at each day's close) =======================
OBS_HRS, OBS_RSI, OBS_DAYS = 21, 70, 10

def rsi_full(s, n):
    dl = s.diff(); up = dl.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-dl.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    r = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    return r.where(~((dn == 0) & (up > 0)), 100.0)              # only gains -> RSI 100

@st.cache_data(ttl=3600, show_spinner=False)
def imp_observe(hour_key):
    rows = []
    for s, d in angel_1h_all(hour_key).items():
        c = d.Close
        s21 = c.rolling(21).mean(); a = (c > s21).astype(int)
        st21 = a.groupby((a != a.shift()).cumsum()).cumsum() * a
        day = pd.Index([ix.date() for ix in d.index])
        dc = c.groupby(day).last()                              # daily close (last finished hourly candle)
        r8 = rsi_full(dc, 8)
        hrs = st21.groupby(day).last()
        d21 = ((c / s21 - 1) * 100).groupby(day).last()
        for dt in dc.index:
            rows.append({"Date": dt, "Stock": s, "Sector": SYM2SEC[s], "Close": round(float(dc[dt]), 2),
                         "Hrs above SMA21": int(hrs[dt]), "% above SMA21": round(float(d21[dt]), 2) if pd.notna(d21[dt]) else None,
                         "Daily RSI8": round(float(r8[dt]), 1) if pd.notna(r8[dt]) else None,
                         "ok": bool(hrs[dt] >= OBS_HRS and pd.notna(r8[dt]) and r8[dt] > OBS_RSI), "Now": float(dc.iloc[-1])})
    R = pd.DataFrame(rows)
    if R.empty: return R, R, None
    R = R.sort_values(["Stock", "Date"])
    R["NEW"] = R.ok & ~R.groupby("Stock").ok.shift(1, fill_value=False)
    days = sorted(R.Date.unique()); last = days[-1]
    R["To now %"] = ((R.Now / R.Close - 1) * 100).round(2) + 0.0
    # FIRST in sector = no stock of that sector was in the list during the previous 3 sessions
    okd = R[R.ok]
    sec_days = {(r.Sector, r.Date) for r in okd.itertuples()}
    pos = {dd: i for i, dd in enumerate(days)}
    def first(r):
        i = pos[r.Date]
        return not any((r.Sector, days[j]) in sec_days for j in range(max(0, i - 3), i))
    R["First in sector"] = [first(r) if r.NEW else False for r in R.itertuples()]
    R["Check"] = np.where(R["To now %"] < -25, "split/bonus?", "")
    keep = set(days[-OBS_DAYS:])
    H = R[R.ok & R.Date.isin(keep)].copy()
    T = H[H.Date == last].copy()
    return H, T, last

def dl(df, name, key, day=None):
    """download button with a clear file name: NAME_YYYY-MM-DD_HHMM.csv"""
    stamp = f"{day or today_ist()}_{datetime.now(IST).strftime('%H%M')}"
    st.download_button(f"Download {name}", df.to_csv(index=False).encode(), file_name=f"{name}_{stamp}.csv",
                       mime="text/csv", key=key)

@st.fragment(run_every=REFRESH_SEC)
def board():
    try:
        S, base_day, nifty, sday, days = build(pick)
    except Exception as e:
        st.error(f"Yahoo refresh error: {e}"); return
    st.session_state["days"] = [d.strftime("%d-%b-%Y") for d in days]
    now = datetime.now(IST).strftime("%H:%M:%S")
    if S.empty:
        st.info(f"No data from Yahoo yet. Checked {now} IST")
        return
    live = sday == today_ist()
    head = "**LIVE**" if live else f"**Session {sday.strftime('%d-%b-%Y')}** (market closed - showing that day's close)"
    S["5d vs sector"] = (S.r5 - S.groupby("Sector")["r5"].transform("median")).round(2)
    g = S.groupby("Sector").agg(Stocks=("Stock", "size"), **{"Gap %": ("Gap %", "median"),
            "From open %": ("From open %", "median"), "Day %": ("Day %", "median"),
            "Up": ("From open %", lambda x: int((x > 0).sum()))}).reset_index()
    n_up, n_dn = int((g["Gap %"] >= 0.5).sum()), int((g["Gap %"] <= -0.5).sum())
    g["Side"] = np.where(g["Day %"] > 0, "CE", "PE")
    def tags(r):
        t = []
        if r.Sector in news_ce or r.Sector in news_pe: t.append("NEWS")
        if abs(r["Gap %"]) >= 1.5: t.append("STRONG")
        if (r["Gap %"] >= 0.5 and n_up >= 3) or (r["Gap %"] <= -0.5 and n_dn >= 3): t.append("BROAD")
        return " ".join(t)
    g["Tags"] = g.apply(tags, axis=1)
    g["_n"] = g.Sector.isin(news_ce + news_pe)
    g = g.assign(_a=g["Day %"].abs()).sort_values(["_n", "_a"], ascending=[False, False]).drop(columns=["_n", "_a"])
    nf = ""
    if nifty is not None and len(nifty):
        nf = f" | NIFTY {nifty.Close.iloc[-1]:.1f}"
    st.markdown(f"{head} | checked {now} IST | prev day {base_day}{nf} | sectors gapping >=0.5%: **up {n_up} / down {n_dn}**")
    st.subheader("Sectors")
    st.dataframe(g[["Sector", "Tags", "Side", "Gap %", "From open %", "Day %", "Up", "Stocks"]].round(2),
                 hide_index=True, width="stretch")
    dl(g[["Sector", "Tags", "Side", "Gap %", "From open %", "Day %", "Up", "Stocks"]].round(2), "SECTORS", "dl_sec", sday)
    ce_secs = list(dict.fromkeys(news_ce + list(g[g.Side == "CE"].Sector.head(3))))
    pe_secs = list(dict.fromkeys(news_pe + list(g[g.Side == "PE"].Sector.head(2))))
    cols = ["Stock", "Tag", "Sector", "LTP", "Gap %", "From open %", "Next ZGL", "Room %", "RVOL", "RVOL rank", "Shares (L)", "Open", "PDH", "PDL", "5d vs sector"]
    ce = S[S.Sector.isin(ce_secs)].copy()
    ce["Tag"] = np.where(ce.Inside, "INSIDE", "") + np.where(ce.Sector.isin(news_ce), " NEWS", "") + np.where(ce["Above PDH"], " >PDH", "")
    ce = ce.sort_values("From open %", ascending=False)
    pe = S[S.Sector.isin(pe_secs)].copy()
    pe_pick = pe.Inside & (pe["5d vs sector"] >= 2)
    pe["Tag"] = np.where(pe_pick, "PICK", np.where(pe.Inside, "INSIDE", "")) + np.where(pe.Sector.isin(news_pe), " NEWS", "") + np.where(pe["Below PDL"], " <PDL", "")
    pe = pe.assign(_p=pe_pick).sort_values(["_p", "Inside", "5d vs sector"], ascending=[False, False, False])
    zm = zgl_map(str(today_ist()), str(sday))
    for tb, sd in ((ce, "CE"), (pe, "PE")):
        nz = [room_to_next(zm.get(r.Stock, []), r.LTP, sd) for _, r in tb.iterrows()]
        tb["Next ZGL"] = [None if a is None else round(a, 2) for a, _ in nz]
        tb["Room %"] = [None if b is None else round(b, 2) for _, b in nz]
    for tb in (ce, pe):
        tb["RVOL rank"] = tb.RVOL.rank(ascending=False, method="min").astype("Int64")
    raw1 = load_live(str(int(time.time()) // REFRESH_SEC))
    log = []
    for tb, side in ((ce, "CE"), (pe, "PE")):
        bt, al = [], []
        for _, r in tb.iterrows():
            ev = None
            try:
                d1 = frame(raw1, r.Stock + ".NS")
                if d1 is not None: ev = stock_events(d1, sday, side, r.PDH, r.PDL)
            except Exception:
                ev = None
            bt.append(ev["brk"].strftime("%H:%M") if ev and ev["brk"] is not None else "")
            al.append((ev["since"].strftime("%H:%M") if ev["since"] is not None else "on") if ev and ev["now"] else "")
            if ev:
                if ev["brk"] is not None:
                    log.append({"Time": ev["brk"], "Stock": r.Stock, "Side": side, "Sector": r.Sector,
                                "Event": "crossed PDH" if side == "CE" else "broke PDL", "Price": round(ev["brk_px"], 2)})
                if r.Inside:
                    for ts, px in ev["aligns"]:
                        log.append({"Time": ts, "Stock": r.Stock, "Side": side, "Sector": r.Sector,
                                    "Event": "RSI 1m+5m+15m aligned", "Price": round(px, 2)})
        tb["PDH time" if side == "CE" else "PDL time"] = bt
        tb["RSI align"] = np.where(tb.Inside, al, "")
    cols_ce = ["Stock", "Tag", "RSI align", "PDH time"] + cols[2:]
    cols_pe = ["Stock", "Tag", "RSI align", "PDL time"] + cols[2:]
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("CE stocks")
        st.dataframe(ce[cols_ce], hide_index=True, width="stretch")
        dl(ce[cols_ce], "CE", "dl_ce", sday)
    with c2:
        st.subheader("PE stocks")
        st.dataframe(pe[cols_pe], hide_index=True, width="stretch")
        dl(pe[cols_pe], "PE", "dl_pe", sday)
    # alerts: news-sector stock crossing PDH (CE) / PDL (PE)
    seen = st.session_state.setdefault("alerted", set())
    for _, r in ce[ce.Sector.isin(news_ce) & ce["Above PDH"]].iterrows():
        if "CE" + r.Stock not in seen:
            seen.add("CE" + r.Stock); st.toast(f"CE {r.Stock} crossed PDH {r.PDH}")
    for _, r in pe[pe.Sector.isin(news_pe) & pe["Below PDL"]].iterrows():
        if "PE" + r.Stock not in seen:
            seen.add("PE" + r.Stock); st.toast(f"PE {r.Stock} broke PDL {r.PDL}")
    st.subheader("Alerts (time = candle close, IST)")
    st.caption("RSI aligned = RSI 15 above its 10-candle average on 1m, 5m and 15m together (CE) / below on all three (PE); "
               "only INSIDE stocks; only closed 5m/15m candles used. Stock price data (Yahoo).")
    if log:
        L = pd.DataFrame(log).sort_values("Time", ascending=False)
        for _, r in L[L.Event.str.startswith("RSI")].iterrows():
            k = f"AL{r.Side}{r.Stock}{r.Time}"
            if live and k not in seen:
                seen.add(k); st.toast(f"{r.Side} {r.Stock} RSI aligned {r.Time.strftime('%H:%M')} @ {r.Price}")
        L["Time"] = L.Time.dt.strftime("%H:%M")
        st.dataframe(L, hide_index=True, width="stretch", height=360)
        dl(L, "ALERTS", "dl_alerts", sday)
    else:
        st.write("No alerts yet.")


tab1, tab5, tab4, tab2, tab3 = st.tabs(["Live board", "IMP Observe", "1h SMA9 watch", "Positional priority", "Option charts"])

with tab1:
    board()

with tab2:
    st.caption("POSITIONAL_PRIORITY_ZGL. Side = original GAPBOARD direction (LTP vs previous close). The top 26 by the Yahoo part "
               "(trend 25 + sector 20 + volume 15 + ZGL room 10) get the Angel part (option RSI 1h(5) 15, futures price & OI 10, "
               "spread 5) and a full 100-point class. No option data = WAIT. 7-cond = RSI6 >70 (<30 PE), SMA20, SMA200, "
               "Supertrend 7,3, RVOL >=1.2, shares >=50,000, option RSI1h(5) >70. Weights not forward-tested. Manual entry and exit only.")
    if st.button("Refresh scores"):
        positional_table.clear(); enrich_top.clear()
    try:
        PT = positional_table(str(today_ist()), str(int(time.time()) // 300))
    except Exception as e:
        PT = pd.DataFrame(); st.error(f"Yahoo error: {e}")
    TOP = pd.DataFrame()
    if len(PT):
        if angel_ready():
            try:
                TOP = enrich_top(PT.head(TOP_N).to_dict("records"), str(int(time.time()) // 300))
            except Exception as e:
                st.warning(f"Angel data not added ({e}). Every stock shows WAIT.")
        else:
            st.warning("Angel One login not set up (Streamlit Secrets) - every stock shows WAIT.")
        REST = PT.iloc[TOP_N:].copy() if len(TOP) else PT.copy()
        REST["Data"] = "WAIT: no option data (outside top 26)" if len(TOP) else "WAIT: no Angel data"
        lg = log_load()
        if len(TOP):
            lg = update_log(TOP)
            try:
                live_now = load_live(str(int(time.time()) // REFRESH_SEC))
            except Exception:
                live_now = None
            TOP["Sustained (30m)"] = [sustained(live_now, r.Stock, r.Side) if live_now is not None else "" for r in TOP.itertuples()]
            day = str(today_ist())
            fe = [lg.get(f"{day}|{r.Stock}|{r.Side}") for r in TOP.itertuples()]
            TOP["First seen"] = [e["first_time"] if e else "" for e in fe]
            TOP["First premium"] = [e["first_premium"] if e else None for e in fe]
            TOP["Premium chg %"] = [round((r["Option LTP"] / e["first_premium"] - 1) * 100, 1)
                                    if e and e.get("first_premium") and r["Option LTP"] else None
                                    for (_, r), e in zip(TOP.iterrows(), fe)]
            TOP = TOP.sort_values("Score", ascending=False, na_position="last")
        ALL = pd.concat([TOP, REST], ignore_index=True)

        # ---- top 2 (gold) + voice alert on a new HIGH PRIORITY ----
        hp = TOP[TOP.Class == "HIGH PRIORITY"].head(2) if len(TOP) else pd.DataFrame()
        top2 = hp if len(hp) else (TOP.dropna(subset=["Score"]).head(2) if len(TOP) else pd.DataFrame())
        spoken = st.session_state.setdefault("spoken", set())
        say = []
        for _, r in hp.iterrows():
            k = f"{today_ist()}|{r.Stock}|{r.Side}"
            if k not in spoken:
                spoken.add(k)
                st.toast(f"HIGH PRIORITY {r.Side} {r.Stock} - score {r.Score}")
                say.append(f"{r.Stock} {'call' if r.Side == 'CE' else 'put'}")
        if say:
            voice("High priority. " + ". ".join(say) + ".")             # one spoken alert for all new ones
        st.markdown("""<style>@keyframes gold{0%{box-shadow:0 0 0 2px #ffd700}50%{box-shadow:0 0 14px 4px #ffd700}100%{box-shadow:0 0 0 2px #ffd700}}
        .gcard{border:2px solid #ffd700;border-radius:10px;padding:10px 14px;margin:6px 0;animation:gold 1.4s infinite}
        .rbox{border:2px solid #888;border-radius:10px;padding:8px 12px;margin:6px 0}</style>""", unsafe_allow_html=True)
        if len(top2):
            if hp.empty: st.info("No stock reaches HIGH PRIORITY (85+) now - showing the top 2 by score.")
            cols = st.columns(2)
            for i, (_, r) in enumerate(top2.iterrows()):
                nz = "open sky" if r["Next ZGL"] is None or pd.isna(r["Next ZGL"]) else f'{r["Next ZGL"]:g} ({r["Room %"]}%)'
                fp = "-" if r.get("First premium") is None or pd.isna(r.get("First premium")) else f'{r["First premium"]:g} at {r["First seen"]}'
                cols[i].markdown(f"""<div class="gcard"><b>{r.Side} {r.Stock}</b> &nbsp; {r.Sector} &nbsp; <b>{r.get("Contract", "-")}</b><br>
                Score <b>{r.Score}</b> - {r.Class} | 7-cond {r["7-cond"]} | OR discovery {r["OR discovery"] or "no"}<br>
                LTP {r.LTP} ({r["Day %"]}%) | option {r.get("Option LTP")} | first premium {fp}<br>
                next ZGL {nz} | sustained {r.get("Sustained (30m)", "")} | PDH/PDL break {r["PDH/PDL break"] or "no"}</div>""",
                                 unsafe_allow_html=True)

            # ---- overnight review 3:00 - 3:15 PM ----
            nowt = datetime.now(IST).time()
            live_win = dtime(15, 0) <= nowt < dtime(15, 15)
            st.subheader("Overnight review" + (" - REVIEW NOW (3:00-3:15 PM)" if live_win else " (review window 3:00-3:15 PM)"))
            rv = []
            for _, r in top2.iterrows():
                try:
                    dte = (datetime.strptime(str(r.Expiry), "%Y-%m-%d").date() - today_ist()).days
                except Exception:
                    dte = None
                prem = r.get("Option LTP")
                rv.append({"Stock": r.Stock, "Side": r.Side, "Contract": r.get("Contract"), "Days to expiry": dte,
                           "Premium now": prem, "First premium": r.get("First premium"), "Chg %": r.get("Premium chg %"),
                           "Lot": r.get("Lot"), "Max loss / lot (Rs)": None if prem is None or pd.isna(prem) or pd.isna(r.get("Lot")) else round(prem * r.Lot),
                           "Avg overnight gap 20d %": r["Avg gap 20d %"],
                           "ZGL support" if r.Side == "CE" else "ZGL resistance": r["ZGL support"], "Distance %": r["Support %"],
                           "Sustained (30m)": r.get("Sustained (30m)"), "7-cond": r["7-cond"], "Class": r.Class})
            st.markdown(f'<div class="{"gcard" if live_win else "rbox"}">Check: expiry / time decay (days to expiry), overnight gap risk '
                        f'(average gap), max acceptable loss (full premium x lot), and ZGL support/resistance distance.</div>',
                        unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(rv), hide_index=True, width="stretch")

        # ---- full table ----
        f1, f2, f3 = st.columns(3)
        side_f = f1.multiselect("Side", ["CE", "PE"], default=["CE", "PE"])
        cls_f = f2.multiselect("Class", ["HIGH PRIORITY", "STRENGTHENING", "WATCH", "LOW PRIORITY", "WAIT"],
                               default=["HIGH PRIORITY", "STRENGTHENING", "WATCH"])
        sec_f = f3.multiselect("Sector", list(SECTORS))
        V = ALL[ALL.Side.isin(side_f) & ALL.Class.isin(cls_f)]
        if sec_f: V = V[V.Sector.isin(sec_f)]
        show = ["Stock", "Side", "Class", "Score", "7-cond", "OR discovery", "Sector", "LTP", "Day %", "Contract", "Option LTP",
                "First premium", "First seen", "Premium chg %", "Sustained (30m)", "Trend /25", "Sector /20", "Volume /15",
                "ZGL room /10", "Opt RSI1h /15", "Fut OI /10", "Spread /5", "Partial /70", "Next ZGL", "Room %", "ZGL support",
                "Support %", "PDH/PDL break", "RSI6", "Supertrend", "RVOL", "Shares today", "Opt RSI1h(5)", "Spread %", "Fut %",
                "Fut OI chg %", "Expiry", "Lot", "Avg gap 20d %", "Data"]
        V = V[[c for c in show if c in V.columns]]
        st.dataframe(V, hide_index=True, width="stretch", height=520)
        dl(V, "POSITIONAL", "dl_pos")

        # ---- next session: contracts first flagged on earlier days ----
        prev = {k: v for k, v in lg.items() if k.split("|")[0] < str(today_ist())}
        if prev:
            st.subheader("Carried from earlier sessions (same option contract)")
            now_q = {}
            if angel_ready():
                try:
                    now_q = angel_quotes(sorted({v["token"] for v in prev.values() if v.get("token")}))
                except Exception:
                    now_q = {}
            cr = []
            for k, v in sorted(prev.items(), reverse=True):
                dday, sym, sd = k.split("|")
                q = now_q.get(str(v.get("token")), {})
                pn = q.get("ltp")
                cr.append({"Flagged on": dday, "First seen": v.get("first_time"), "Stock": sym, "Side": sd,
                           "Contract": v.get("contract"), "Best class": v.get("best_class"),
                           "First premium": v.get("first_premium"), "Last premium that day": v.get("last_premium"),
                           "Premium now": pn,
                           "Chg % from first": None if pn is None or not v.get("first_premium") else round((float(pn) / v["first_premium"] - 1) * 100, 1)})
            CR = pd.DataFrame(cr)
            st.dataframe(CR, hide_index=True, width="stretch")
            dl(CR, "CARRY_OVER", "dl_carry")
        st.caption("Holding notes (from the file): don't exit only on 1m/5m RSI weakness; watch the 1h chart, sector reversal and ZGL "
                   "support/resistance; review overnight holding 3:00-3:15 PM; check expiry, time decay, gap risk and max loss. "
                   "The first-premium log is kept on the Streamlit server and is cleared if the app restarts (e.g. after a GitHub update).")
        st.session_state["top_rows"] = (TOP[["Stock", "Side", "LTP", "Class", "Score", "Contract", "Expiry", "Strike"]]
                                        .to_dict("records") if len(TOP) and "Contract" in TOP.columns else
                                        PT.head(TOP_N)[["Stock", "Side", "LTP"]].to_dict("records"))

with tab3:
    if not angel_ready():
        st.error("Option charts need your Angel One login in Streamlit Secrets. Yahoo has no NSE option prices.")
    else:
        tops = st.session_state.get("top_rows", [])[:TOP_N]
        c1, c2, c3 = st.columns([1, 2.2, 2])
        tf = c1.selectbox("Timeframe (all charts)", list(ANGEL_IV), index=2)
        WINS = {"W1 (1-6)": (0, 6), "W2 (7-12)": (6, 12), "W3 (13-18)": (12, 18), "W4 (19-26)": (18, 26)}
        win = c2.radio("Window", list(WINS), horizontal=True)
        c3.caption("26 seats = 6 + 6 + 6 + 8, in Positional priority order. Gold border = top-2 HIGH PRIORITY. "
                   "Grey line + yellow ZGL + red PDH/PDL = stock, right axis.")
        with st.expander("Indicator settings"):
            a1, a2, a3, a4, a5, a6, a7, a8 = st.columns(8)
            ema_n = a1.number_input("EMA", 2, 400, 89)
            s1 = a2.number_input("SMA fast", 2, 400, 20)
            s2 = a3.number_input("SMA slow", 2, 400, 200)
            rsi_n = a4.number_input("RSI length", 2, 100, 15)
            rsi_ma = a5.number_input("RSI MA (candles)", 1, 100, 10)
            st_n = a6.number_input("Supertrend ATR", 2, 50, 7)
            st_m = a7.number_input("Supertrend mult", 0.5, 10.0, 3.0, step=0.5)
            show_z = a8.checkbox("Stock + ZGL (right axis)", value=True)
        ind = (int(ema_n), int(s1), int(s2), int(rsi_n), int(rsi_ma), int(st_n), float(st_m), show_z)
        st.markdown("""<style>@keyframes goldc{0%{box-shadow:0 0 0 3px #ffd700}50%{box-shadow:0 0 18px 6px #ffd700}100%{box-shadow:0 0 0 3px #ffd700}}
        .st-key-gold0, .st-key-gold1 {border:3px solid #ffd700 !important;border-radius:10px;padding:6px;animation:goldc 1.4s infinite}</style>""",
                    unsafe_allow_html=True)
        gold = [(r["Stock"], r["Side"]) for r in tops if r.get("Class") == "HIGH PRIORITY"][:2]
        if not tops:
            st.info("Waiting for Positional priority scores ...")
        lo, hi = WINS[win]
        grid = st.columns(2)
        for j, r in enumerate(tops[lo:hi]):
            i = lo + j
            with grid[j % 2]:
                gk = gold.index((r["Stock"], r["Side"])) if (r["Stock"], r["Side"]) in gold else None
                box = st.container(key=f"gold{gk}") if gk is not None else st.container()
                with box:
                    st.markdown(f"**#{i + 1}  {r['Side']} {r['Stock']}**  {r.get('Class', '')}  {'' if r.get('Score') is None else r.get('Score')}")
                    try:
                        if isinstance(r.get("Contract"), str) and r.get("Expiry"):
                            exp = datetime.strptime(str(r["Expiry"]), "%Y-%m-%d").date(); stk = float(r["Strike"])
                        else:
                            c = atm_contract(r["Stock"], r["Side"], float(r["LTP"]))
                            if c is None:
                                st.warning(f"{r['Stock']}: no option contract found"); continue
                            exp, stk = c.exp, c.strike
                        draw_option_chart(r["Stock"], r["Side"], exp, stk, tf, *ind, height=520, key=f"auto{i}")
                    except Exception as e:
                        st.error(f"{r['Side']} {r['Stock']}: {e}")
        with st.expander("Open any other stock / strike"):
            m1, m2, m3, m4 = st.columns([2, 1, 1.4, 1.4])
            sym = m1.selectbox("Stock", list(SYM2SEC))
            side = m2.selectbox("Side", ["CE", "PE"])
            try:
                oc = contracts(sym, side)
            except Exception as e:
                oc = pd.DataFrame(); st.error(f"Angel instrument list error: {e}")
            if len(oc):
                exps = sorted(oc.exp.unique()); de = pick_expiry(exps)
                expiry = m3.selectbox("Expiry", exps, index=exps.index(de))
                strikes = sorted(oc[oc.exp == expiry].strike.unique())
                try:
                    spot = float(frame_v(load_daily(str(today_ist())), sym + ".NS").Close.iloc[-1])
                except Exception:
                    spot = strikes[len(strikes) // 2]
                atm = min(strikes, key=lambda k: abs(k - spot))
                strike = m4.selectbox(f"Strike (ATM {atm:g})", strikes, index=strikes.index(atm))
                try:
                    draw_option_chart(sym, side, expiry, strike, tf, *ind, key="manual")
                except Exception as e:
                    st.error(f"Chart error: {e}")

with tab4:
    st.caption(f"Under observation = stock closing above the 1h SMA 9 for {BUILD_STREAK}+ hourly candles in a row "
               f"(WATCH = {WATCH_STREAK}+, about 3 days). BURST = an hourly candle's volume >= {BURST_X}x the average of the same "
               "hour over the last 5 days. Backtest (218 stocks, 120 sessions): WATCH + BURST -> lift 1.49, median +1.02% "
               "over 3 sessions, 63% up. Entry = next hourly candle. Angel 1h candles, closed candles only. Manual orders only.")
    if not angel_ready():
        st.error("Needs the Angel One login in Streamlit Secrets.")
    else:
        hk = (datetime.now(IST) - timedelta(minutes=16)).strftime("%Y%m%d%H")
        try:
            W = watch_table(hk)
        except Exception as e:
            W = pd.DataFrame(); st.error(f"Angel error: {e}")
        if W.empty:
            st.info("No stock is above its 1h SMA 9 for 14+ hours right now.")
        else:
            zm = zgl_map(str(today_ist()), str(today_ist()))
            nz = [room_to_next(zm.get(r.Stock, []), r.Price, "CE") for _, r in W.iterrows()]
            W.insert(5, "Next ZGL", [None if a is None else round(a, 2) for a, _ in nz])
            W.insert(6, "Room %", [None if b is None else round(b, 2) for _, b in nz])
            n = W.Status.value_counts()
            st.markdown(f"**BURST NOW {n.get('BURST NOW', 0)} | BURST TODAY {n.get('BURST TODAY', 0)} | "
                        f"WATCH {n.get('WATCH', 0)} | BUILDING {n.get('BUILDING', 0)}** | last candle {W['Last candle'].max()}")
            seen = st.session_state.setdefault("burst_seen", set())
            for _, r in W[W.Status == "BURST NOW"].iterrows():
                k = r.Stock + r["Last candle"]
                if k not in seen:
                    seen.add(k); st.toast(f"BURST {r.Stock} ({r.Sector}) {r['Last candle']} - {r['Last hr burst']}x volume, "
                                          f"{r['Streak hrs']} hrs above 1h SMA9")
            st.dataframe(W, hide_index=True, width="stretch", height=640)
            dl(W, "SMA9_WATCH", "dl_watch")

with tab5:
    st.caption(f"Rule at the day's close: 1h close above SMA 21 for {OBS_HRS}+ hourly candles in a row AND daily RSI(8) > {OBS_RSI}. "
               "NEW = in the list today but not the session before. FIRST = first stock of its sector in the list (none of its sector "
               "in the previous 3 sessions). Angel 1h candles, finished candles only. Manual orders only.")
    if not angel_ready():
        st.error("Needs the Angel One login in Streamlit Secrets.")
    else:
        hk = (datetime.now(IST) - timedelta(minutes=16)).strftime("%Y%m%d%H")
        try:
            OH, OT, olast = imp_observe(hk)
        except Exception as e:
            OH = OT = pd.DataFrame(); olast = None; st.error(f"Angel error: {e}")
        if OH.empty:
            st.info("No stock meets the rule in the last 10 sessions.")
        else:
            st.markdown(f"**{pd.Timestamp(olast).strftime('%d-%b-%Y')}: {len(OT)} stocks | NEW today {int(OT.NEW.sum())} | "
                        f"FIRST in sector {int(OT['First in sector'].sum())}**")
            zm = zgl_map(str(today_ist()), str(today_ist()))
            nz = [room_to_next(zm.get(r.Stock, []), r.Close, "CE") for _, r in OT.iterrows()]
            OT["Next ZGL"] = [None if a is None else round(a, 2) for a, _ in nz]
            OT["Room %"] = [None if b is None else round(b, 2) for _, b in nz]
            OT["Tag"] = np.where(OT["First in sector"], "FIRST", np.where(OT.NEW, "NEW", ""))
            OT = OT.sort_values(["First in sector", "NEW", "Daily RSI8"], ascending=False)
            st.dataframe(OT[["Stock", "Tag", "Sector", "Close", "Hrs above SMA21", "% above SMA21", "Daily RSI8", "Next ZGL", "Room %"]],
                         hide_index=True, width="stretch")
            dl(OT[["Stock", "Tag", "Sector", "Close", "Hrs above SMA21", "% above SMA21", "Daily RSI8", "Next ZGL", "Room %"]],
               "IMP_OBSERVE", "dl_obs")
            st.subheader("By date - new stocks each session")
            cnt = OH.groupby("Date").agg(Total=("Stock", "size"), New=("NEW", "sum"), First=("First in sector", "sum")).reset_index()
            cnt = cnt.sort_values("Date", ascending=False)
            cnt["Date"] = [pd.Timestamp(x).strftime("%d-%b") for x in cnt.Date]
            c1, c2 = st.columns([1, 3])
            c1.dataframe(cnt, hide_index=True, width="stretch")
            N = OH[OH.NEW].sort_values(["Date", "First in sector", "Sector"], ascending=[False, False, True]).copy()
            N["Tag"] = np.where(N["First in sector"], "FIRST", "NEW")
            N["Date"] = [pd.Timestamp(x).strftime("%d-%b") for x in N.Date]
            N = N.rename(columns={"Close": "Close that day"})
            c2.dataframe(N[["Date", "Stock", "Tag", "Sector", "Close that day", "To now %", "Daily RSI8", "Hrs above SMA21", "Check"]],
                         hide_index=True, width="stretch", height=520)
            st.subheader("By sector - when each joined")
            S = OH[OH.NEW].copy(); S["d"] = [pd.Timestamp(x).strftime("%d-%b") for x in S.Date]
            g = S.sort_values("Date").groupby("Sector").apply(
                lambda x: " -> ".join(f"{dd}: {', '.join(x[x.d == dd].Stock)}" for dd in dict.fromkeys(x.d)))
            st.dataframe(pd.DataFrame({"Sector": g.index, "Joined (date: stocks)": g.values}), hide_index=True, width="stretch")
