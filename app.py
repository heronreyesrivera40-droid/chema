import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.io as pio
import yfinance as yf
from datetime import datetime

st.set_page_config(page_title="Opciones HOY QQQ + Anomalías NDX", layout="wide", page_icon="📊")

st.markdown("""
<style>
  .stApp { background-color: #0a0a0a; color: #e0e0e0; }
  h1, h2, h3 { color: #00ffaa; }
  .metric-card { background: #1a1a1a; padding: 14px; border-radius: 8px; border: 1px solid #333; text-align: center; }
  .metric-title { color: #888; font-size: 12px; }
  .metric-value { font-size: 20px; font-weight: bold; color: #ffaa00; }
</style>
""", unsafe_allow_html=True)

pio.templates.default = "plotly_dark"
st.markdown("<h1>📊 Opciones HOY (QQQ) + Anomalías NDX</h1>", unsafe_allow_html=True)

@st.fragment(run_every="30s")
def dashboard():
    # ================= 1. CADENA DE OPCIONES REAL DE HOY (QQQ) =================
    ticker = yf.Ticker("QQQ")
    spot_qqq = float(ticker.fast_info['last_price'])

    # Fecha de vencimiento más cercana (hoy o siguiente disponible)
    expiraciones = ticker.options
    if not expiraciones:
        st.error("No hay cadena de opciones disponible.")
        return
    # Buscar vencimiento de hoy o el más cercano
    hoy = datetime.now().strftime("%Y-%m-%d")
    exp_hoy = hoy if hoy in expiraciones else expiraciones[0]

    chain = ticker.option_chain(exp_hoy)
    calls = chain.calls
    puts = chain.puts

    # Combinar strikes
    strikes = sorted(set(calls['strike']).union(set(puts['strike'])))
    strikes = [s for s in strikes if abs(s - spot_qqq) < 15]  # rango cerca del spot

    # Open Interest por strike (real de hoy)
    call_oi = calls.set_index('strike')['openInterest'].reindex(strikes).fillna(0)
    put_oi = puts.set_index('strike')['openInterest'].reindex(strikes).fillna(0)
    call_vol = calls.set_index('strike')['volume'].reindex(strikes).fillna(0)
    put_vol = puts.set_index('strike')['volume'].reindex(strikes).fillna(0)

    # Perfil de Gamma/DEX aproximado con OI real (ponderado por proximidad al spot)
    distancia = np.abs(np.array(strikes) - spot_qqq)
    peso_gamma = np.exp(-(distancia ** 2) / 25)

    # Call gamma positivo, Put gamma negativo (aprox estándar de dealers)
    gamma_call = (call_oi.values * peso_gamma) / 1e4
    gamma_put = -(put_oi.values * peso_gamma) / 1e4
    gamma_total = gamma_call + gamma_put

    dex_call = call_oi.values / 1e4
    dex_put = -put_oi.values / 1e4
    dex_total = dex_call + dex_put

    # Niveles reales de hoy
    idx_call_wall = int(np.argmax(call_oi.values))
    idx_put_wall = int(np.argmax(put_oi.values))
    call_wall = strikes[idx_call_wall]
    put_wall = strikes[idx_put_wall]

    # Max Pain: strike donde el dolor total de opciones es mínimo
    max_pain_dolor = []
    for K in strikes:
        dolor_calls = np.sum(np.maximum(K - np.array(strikes), 0) * call_oi.values)
        dolor_puts = np.sum(np.maximum(np.array(strikes) - K, 0) * put_oi.values)
        max_pain_dolor.append(dolor_calls + dolor_puts)
    max_pain = strikes[int(np.argmin(max_pain_dolor))]

    # Gamma Flip: primer strike donde la gamma acumulada cambia de signo
    gamma_cum = np.cumsum(gamma_total)
    flip_idx = np.where(np.diff(np.sign(gamma_cum)))[0]
    gamma_flip = strikes[flip_idx[0]] if len(flip_idx) > 0 else strikes[0]

    # ================= 2. TARJETAS DE NIVELES =================
    st.markdown(f"### 📋 Opciones HOY — QQQ | Spot: {spot_qqq:.2f} | Exp: {exp_hoy}")
    c1, c2, c3, c4, c5 = st.columns(5)
    def card(col, title, val, color="#ffaa00"):
        col.markdown(f"<div class='metric-card'><div class='metric-title'>{title}</div><div class='metric-value' style='color:{color}'>{val}</div></div>", unsafe_allow_html=True)

    card(c1, "Spot QQQ", f"{spot_qqq:.2f}", "#00ffaa")
    card(c2, "Call Wall", f"{call_wall:.2f}", "#ff3333")
    card(c3, "Put Wall", f"{put_wall:.2f}", "#00ff88")
    card(c4, "Max Pain", f"{max_pain:.2f}", "#ffaa00")
    card(c5, "Gamma Flip", f"{gamma_flip:.2f}", "#ff00ff")

    # ================= 3. GRÁFICOS GEX / DEX =================
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True,
                        subplot_titles=("DEX por Strike", "Gamma por Strike", "Gamma Acumulado"))

    fig.add_trace(go.Bar(y=strikes, x=dex_total, orientation='h', marker_color='#ffaa00', name='DEX'), row=1, col=1)
    fig.add_trace(go.Bar(y=strikes, x=gamma_total, orientation='h',
                         marker_color=['#00ff88' if v > 0 else '#ff3333' for v in gamma_total], name='Gamma'), row=1, col=2)
    fig.add_trace(go.Bar(y=strikes, x=gamma_cum, orientation='h', marker_color='#ffaa00', name='Gamma Acum.'), row=1, col=3)

    fig.add_hline(y=spot_qqq, line_dash="dash", line_color="cyan", row=1, col=1)
    fig.add_hline(y=call_wall, line_dash="dash", line_color="red", row=1, col=2)
    fig.add_hline(y=put_wall, line_dash="dash", line_color="green", row=1, col=2)
    fig.add_hline(y=max_pain, line_dash="dash", line_color="yellow", row=1, col=2)
    fig.add_hline(y=gamma_flip, line_dash="dash", line_color="magenta", row=1, col=3)

    fig.update_layout(template="plotly_dark", height=600,
                      paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a',
                      showlegend=False, margin=dict(l=30, r=30, t=40, b=30),
                      font=dict(color='#fff'))
    st.plotly_chart(fig, use_container_width=True, theme=None)

    # ================= 4. ANOMALÍAS NDX =================
    st.markdown("### 📈 Anomalías en Rendimientos Logarítmicos (Predictivo) - NASDAQ 100")
    df_ndx = yf.download("^NDX", period="10d", interval="15m", progress=False)
    if isinstance(df_ndx.columns, pd.MultiIndex):
        df_ndx.columns = df_ndx.columns.get_level_values(0)
    df_ndx = df_ndx.dropna()
    df_ndx['Log_Ret'] = np.log(df_ndx['Close'] / df_ndx['Close'].shift(1))
    df_ndx = df_ndx.dropna()

    media = df_ndx['Log_Ret'].rolling(50).mean()
    std = df_ndx['Log_Ret'].rolling(50).std()
    upper = media + 2 * std
    lower = media - 2 * std

    anomalias = df_ndx[(df_ndx['Log_Ret'] > upper) | (df_ndx['Log_Ret'] < lower)]

    fig_anom = go.Figure()
    fig_anom.add_trace(go.Scatter(x=df_ndx.index, y=df_ndx['Log_Ret'], name='Log Return', line=dict(color='#888')))
    fig_anom.add_trace(go.Scatter(x=df_ndx.index, y=upper, name='Upper', line=dict(color='#ff3333', dash='dash')))
    fig_anom.add_trace(go.Scatter(x=df_ndx.index, y=lower, name='Lower', line=dict(color='#00ff88', dash='dash')))
    fig_anom.add_trace(go.Scatter(x=anomalias.index, y=anomalias['Log_Ret'], mode='markers', name='Anomalías', marker=dict(color='#ffaa00', size=6)))

    fig_anom.update_layout(template="plotly_dark", height=450,
                           paper_bgcolor='#0a0a0a', plot_bgcolor='#0a0a0a',
                           margin=dict(l=40, r=40, t=40, b=30))
    st.plotly_chart(fig_anom, use_container_width=True, theme=None)

    st.caption("Última actualización: " + pd.Timestamp.now().strftime("%H:%M:%S"))

dashboard()
