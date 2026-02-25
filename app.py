import yfinance as yf
import pandas as pd
import numpy as np
import streamlit as st
from datetime import date

# =============================
# PARAMETRY STRATEGII
# =============================

EMA_FAST = 150
EMA_SLOW = 200

VOL_TARGET = 0.30        # 30% rocznie
VOL_LOOKBACK = 20        # dni
MAX_SCALER = 1.0         # nie zwiększamy ponad bazowe

LEVERAGE = 3.0
CASH_RATE_ANNUAL = 0.02

# =============================
# UI
# =============================

st.set_page_config(page_title="SP500 Vol Target Dashboard", layout="centered")

st.title("📈 SP500 x3 – Volatility Targeting Dashboard")
st.write("Decyzja tradingowa **na dziś** (EMA150/200 + vol targeting)")

# =============================
# DANE
# =============================

@st.cache_data
def load_data():
    df = yf.download("SPY", period="3y", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[["Close"]].rename(columns={"Close": "SP500"})

df = load_data()
df["RETURN"] = df["SP500"].pct_change()

# =============================
# EMA
# =============================

df["EMA_FAST"] = df["SP500"].ewm(span=EMA_FAST, adjust=False).mean()
df["EMA_SLOW"] = df["SP500"].ewm(span=EMA_SLOW, adjust=False).mean()

trend_up = df["EMA_FAST"] > df["EMA_SLOW"]

# =============================
# RAW RETURNS (synthetic 3x)
# =============================

cash_daily = (1 + CASH_RATE_ANNUAL) ** (1/252) - 1

df["RAW_RET"] = np.where(
    trend_up,
    LEVERAGE * df["RETURN"],
    cash_daily
)

# =============================
# VOLATILITY
# =============================

df["ROLLING_VOL"] = df["RAW_RET"].rolling(VOL_LOOKBACK).std() * np.sqrt(252)
df["VOL_SCALER"] = (VOL_TARGET / df["ROLLING_VOL"]).clip(0.0, MAX_SCALER)

# przesunięcie → brak look-ahead
df["VOL_SCALER"] = df["VOL_SCALER"].shift(1)

latest = df.dropna().iloc[-1]

# =============================
# DECYZJA NA DZIŚ
# =============================

in_market = trend_up.iloc[-2]   # sygnał z wczoraj
vol = latest["ROLLING_VOL"]
scaler = latest["VOL_SCALER"]

exposure_pct = scaler * 100
effective_exposure_pct = scaler * LEVERAGE * 100

# =============================
# WYNIKI
# =============================

st.subheader(f"📅 Data: {date.today()}")

col1, col2 = st.columns(2)

with col1:
    st.metric("EMA150", f"{latest['EMA_FAST']:.2f}")
    st.metric("EMA200", f"{latest['EMA_SLOW']:.2f}")

with col2:
    st.metric("Zmienność (annual)", f"{vol*100:.1f}%")
    st.metric("Vol scaler", f"{scaler:.2f}")

st.divider()

if in_market and scaler > 0:
    st.success("✅ SYGNAŁ LONG – MOŻNA BYĆ W RYNKU")
else:
    st.error("❌ BRAK SYGNAŁU – CASH")

st.write("### 📊 Aktualna ekspozycja")

st.write(f"""
- **Ekspozycja portfela:** **{exposure_pct:.1f}%**
- **Efektywna ekspozycja (po 3×):** **{effective_exposure_pct:.1f}%**
""")

st.caption("""
ℹ️ Ekspozycja jest liczona wg volatility targeting.
Rebalansuj tylko, jeśli zmiana ekspozycji > 10–15%.
""")
