# streamlit_app.py - F&O LIVE SECTOR -> STOCK SCANNER (website)
# Data: Yahoo Finance, no login. No volume, no indicators.
# Market closed -> shows the last session; sidebar "Session" picks any of the last ~5 sessions.
import time
from datetime import datetime, timedelta, timezone
import numpy as np, pandas as pd, yfinance as yf, streamlit as st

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
    return yf.download(TICKERS, period="25d", interval="1d", group_by="ticker",
                       auto_adjust=False, threads=True, progress=False)

def base_for(daily, session_day):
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
        rows.append({"Stock": s, "Sector": SYM2SEC[s], "LTP": round(ltp, 2),
                     "Gap %": round((o / b["pdc"] - 1) * 100, 2), "From open %": round((ltp / o - 1) * 100, 2),
                     "Day %": round((ltp / b["pdc"] - 1) * 100, 2), "Open": round(o, 2),
                     "PDH": round(b["pdh"], 2), "PDL": round(b["pdl"], 2),
                     "Inside": bool(b["pdl"] <= o <= b["pdh"]), "r5": b["r5"],
                     "Above PDH": bool(ltp > b["pdh"]), "Below PDL": bool(ltp < b["pdl"])})
    nifty = frame(raw, "^NSEI")
    if nifty is not None:
        nifty = nifty[[ix.tz_convert(IST).date() == sday for ix in nifty.index]]
    return pd.DataFrame(rows), prev_day, nifty, sday, days

st.title("F&O Live Sector Scanner")
with st.sidebar:
    st.markdown("**News sectors** (from the morning brief)")
    news_ce = st.multiselect("CE sectors", list(SECTORS), key="nce")
    news_pe = st.multiselect("PE sectors", list(SECTORS), key="npe")
    pick = st.selectbox("Session", ["Latest"] + st.session_state.get("days", []), key="sess")
    st.caption("STRONG = sector median gap >= 1.5%  |  BROAD = 3+ sectors gapping >= 0.5% same way")
    st.caption("CE: prefer INSIDE (opened inside PDL-PDH)  |  PE PICK = inside + fell least in 5 days")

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
    ce_secs = list(dict.fromkeys(news_ce + list(g[g.Side == "CE"].Sector.head(3))))
    pe_secs = list(dict.fromkeys(news_pe + list(g[g.Side == "PE"].Sector.head(2))))
    cols = ["Stock", "Tag", "Sector", "LTP", "Gap %", "From open %", "Open", "PDH", "PDL", "5d vs sector"]
    ce = S[S.Sector.isin(ce_secs)].copy()
    ce["Tag"] = np.where(ce.Inside, "INSIDE", "") + np.where(ce.Sector.isin(news_ce), " NEWS", "") + np.where(ce["Above PDH"], " >PDH", "")
    ce = ce.sort_values(["Inside", "From open %"], ascending=[False, False])
    pe = S[S.Sector.isin(pe_secs)].copy()
    pe_pick = pe.Inside & (pe["5d vs sector"] >= 2)
    pe["Tag"] = np.where(pe_pick, "PICK", np.where(pe.Inside, "INSIDE", "")) + np.where(pe.Sector.isin(news_pe), " NEWS", "") + np.where(pe["Below PDL"], " <PDL", "")
    pe = pe.assign(_p=pe_pick).sort_values(["_p", "Inside", "5d vs sector"], ascending=[False, False, False])
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("CE stocks")
        st.dataframe(ce[cols], hide_index=True, width="stretch")
    with c2:
        st.subheader("PE stocks")
        st.dataframe(pe[cols], hide_index=True, width="stretch")
    seen = st.session_state.setdefault("alerted", set())
    for _, r in ce[ce.Sector.isin(news_ce) & ce["Above PDH"]].iterrows():
        if "CE" + r.Stock not in seen:
            seen.add("CE" + r.Stock); st.toast(f"CE {r.Stock} crossed PDH {r.PDH}")
    for _, r in pe[pe.Sector.isin(news_pe) & pe["Below PDL"]].iterrows():
        if "PE" + r.Stock not in seen:
            seen.add("PE" + r.Stock); st.toast(f"PE {r.Stock} broke PDL {r.PDL}")

board()
