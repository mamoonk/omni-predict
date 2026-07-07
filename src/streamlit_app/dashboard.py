"""Streamlit dashboard for Stocks & Futures Predictor."""

from __future__ import annotations

import os

import httpx
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from src.streamlit_app.symbols import SP500_SYMBOLS

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
DISCLAIMER = "Not financial advice. For educational purposes only."

st.set_page_config(page_title="Stocks & Futures Predictor", layout="wide")


def init_session_state() -> None:
    defaults = {"token": None, "username": None, "watchlist": []}
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def api_headers() -> dict:
    if st.session_state.token:
        return {"Authorization": f"Bearer {st.session_state.token}"}
    return {}


def register_user(username: str, password: str) -> bool:
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{API_BASE_URL}/auth/register",
                json={"username": username, "password": password},
            )
        if resp.status_code == 201:
            st.session_state.token = resp.json()["access_token"]
            st.session_state.username = username
            return True
        st.error(resp.json().get("detail", "Registration failed"))
    except httpx.ConnectError:
        st.error("Cannot connect to API. Ensure the FastAPI server is running.")
    return False


def login_user(username: str, password: str) -> bool:
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{API_BASE_URL}/auth/login",
                data={"username": username, "password": password},
            )
        if resp.status_code == 200:
            st.session_state.token = resp.json()["access_token"]
            st.session_state.username = username
            return True
        st.error(resp.json().get("detail", "Login failed"))
    except httpx.ConnectError:
        st.error("Cannot connect to API. Ensure the FastAPI server is running.")
    return False


def fetch_prediction(symbol: str, horizon: int) -> dict | None:
    try:
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(
                f"{API_BASE_URL}/predict",
                json={"symbol": symbol, "horizon": horizon},
                headers=api_headers(),
            )
        if resp.status_code == 200:
            return resp.json()
        st.error(resp.json().get("detail", "Prediction failed"))
    except httpx.ConnectError:
        st.error("Cannot connect to API.")
    return None


def load_watchlist() -> None:
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(f"{API_BASE_URL}/watchlist", headers=api_headers())
        if resp.status_code == 200:
            st.session_state.watchlist = [item["symbol"] for item in resp.json()]
    except httpx.ConnectError:
        pass


def add_to_watchlist(symbol: str) -> None:
    with httpx.Client(timeout=30.0) as client:
        client.post(
            f"{API_BASE_URL}/watchlist",
            json={"symbol": symbol},
            headers=api_headers(),
        )
    load_watchlist()


def remove_from_watchlist(symbol: str) -> None:
    with httpx.Client(timeout=30.0) as client:
        client.delete(f"{API_BASE_URL}/watchlist/{symbol}", headers=api_headers())
    load_watchlist()


def signal_color(signal: str) -> str:
    return {"BUY": "green", "SELL": "red", "HOLD": "orange"}.get(signal, "gray")


def fetch_indicators(symbol: str) -> dict | None:
    try:
        with httpx.Client(timeout=30.0) as client:
            resp = client.get(
                f"{API_BASE_URL}/indicators/{symbol}",
                headers=api_headers(),
            )
        if resp.status_code == 200:
            return resp.json()
    except httpx.ConnectError:
        pass
    return None


def render_chart(historical: list, predicted: list, symbol: str, indicators: dict | None = None) -> None:
    hist_dates = [p["date"] for p in historical]
    hist_closes = [p["close"] for p in historical]

    last_date = hist_dates[-1] if hist_dates else ""
    forecast_dates = [f"Day+{i+1}" for i in range(len(predicted))]

    from plotly.subplots import make_subplots
    show_rsi = indicators and st.session_state.get("show_rsi", False)
    show_macd = indicators and st.session_state.get("show_macd", False)
    rows = 1 + int(bool(show_rsi)) + int(bool(show_macd))
    row_heights = [0.6] + [0.2] * (rows - 1) if rows > 1 else [1.0]
    subplot_titles = [f"{symbol} Price"]
    if show_rsi:
        subplot_titles.append("RSI")
    if show_macd:
        subplot_titles.append("MACD")

    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=row_heights, subplot_titles=subplot_titles)

    fig.add_trace(
        go.Scatter(x=hist_dates, y=hist_closes, name="Historical", line=dict(color="blue")),
        row=1, col=1,
    )
    if predicted:
        fig.add_trace(
            go.Scatter(
                x=[last_date] + forecast_dates,
                y=[hist_closes[-1]] + predicted,
                name="Forecast",
                line=dict(color="orange", dash="dash"),
            ),
            row=1, col=1,
        )

    if indicators and st.session_state.get("show_bb", False):
        ind_dates = [p["date"] for p in indicators.get("data", [])]
        bb_upper = [p.get("BB_upper") for p in indicators.get("data", [])]
        bb_lower = [p.get("BB_lower") for p in indicators.get("data", [])]
        fig.add_trace(go.Scatter(x=ind_dates, y=bb_upper, name="BB Upper", line=dict(color="rgba(128,128,128,0.4)", dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=ind_dates, y=bb_lower, name="BB Lower", line=dict(color="rgba(128,128,128,0.4)", dash="dot"), fill="tonexty", fillcolor="rgba(128,128,128,0.08)"), row=1, col=1)

    current_row = 2
    if show_rsi:
        ind_dates = [p["date"] for p in indicators["data"]]
        rsi_vals = [p.get("RSI") for p in indicators["data"]]
        fig.add_trace(go.Scatter(x=ind_dates, y=rsi_vals, name="RSI", line=dict(color="purple")), row=current_row, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=current_row, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=current_row, col=1)
        current_row += 1

    if show_macd:
        ind_dates = [p["date"] for p in indicators["data"]]
        macd_vals = [p.get("MACD") for p in indicators["data"]]
        macd_sig = [p.get("MACD_signal") for p in indicators["data"]]
        fig.add_trace(go.Scatter(x=ind_dates, y=macd_vals, name="MACD", line=dict(color="blue")), row=current_row, col=1)
        fig.add_trace(go.Scatter(x=ind_dates, y=macd_sig, name="Signal", line=dict(color="red")), row=current_row, col=1)

    fig.update_layout(height=400 + 150 * (rows - 1), xaxis_title="Date")
    st.plotly_chart(fig, use_container_width=True)


def sidebar_auth() -> None:
    st.sidebar.title("Account")
    tab_login, tab_register = st.sidebar.tabs(["Login", "Register"])

    with tab_login:
        username = st.text_input("Username", key="login_user")
        password = st.text_input("Password", type="password", key="login_pass")
        if st.button("Login", key="btn_login"):
            if login_user(username, password):
                load_watchlist()
                st.rerun()

    with tab_register:
        new_user = st.text_input("New username", key="reg_user")
        new_pass = st.text_input("New password", type="password", key="reg_pass")
        if st.button("Register", key="btn_register"):
            if register_user(new_user, new_pass):
                load_watchlist()
                st.rerun()

    if st.session_state.username:
        st.sidebar.success(f"Logged in as {st.session_state.username}")
        if st.sidebar.button("Logout"):
            st.session_state.token = None
            st.session_state.username = None
            st.session_state.watchlist = []
            st.rerun()


def main() -> None:
    init_session_state()
    st.title("Stocks & Futures Predictor")
    sidebar_auth()

    if not st.session_state.token:
        st.info("Please log in or register to access predictions.")
        st.markdown(f"---\n*{DISCLAIMER}*")
        return

    load_watchlist()

    col1, col2 = st.columns([3, 1])
    with col1:
        symbol = st.selectbox("Select ticker", SP500_SYMBOLS, index=SP500_SYMBOLS.index("AAPL"))
    with col2:
        horizon = st.number_input("Forecast days", min_value=1, max_value=30, value=7)

    if st.button("Predict", type="primary"):
        with st.spinner(f"Generating {horizon}-day forecast for {symbol}..."):
            result = fetch_prediction(symbol, horizon)
        if result:
            st.session_state["last_prediction"] = result

    if "last_prediction" in st.session_state:
        result = st.session_state["last_prediction"]
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Predicted Price (Day 1)", f"${result['predicted_prices'][0]:,.2f}")
        with m2:
            st.metric("Confidence", f"{result['confidence_score']:.1f}%")
        with m3:
            signal = result["signal"]
            st.markdown(
                f"**Signal:** :{signal_color(signal)}[{signal}]"
            )

        with st.expander("Technical Indicators Overlay"):
            tc1, tc2, tc3 = st.columns(3)
            with tc1:
                st.checkbox("RSI", key="show_rsi")
            with tc2:
                st.checkbox("MACD", key="show_macd")
            with tc3:
                st.checkbox("Bollinger Bands", key="show_bb")

        indicators = None
        if st.session_state.get("show_rsi") or st.session_state.get("show_macd") or st.session_state.get("show_bb"):
            indicators = fetch_indicators(result["symbol"])

        render_chart(result["historical"], result["predicted_prices"], result["symbol"], indicators)
        st.caption(result.get("disclaimer", DISCLAIMER))

    st.subheader("Watchlist")
    wl_col1, wl_col2 = st.columns([3, 1])
    with wl_col1:
        wl_symbol = st.selectbox("Add to watchlist", SP500_SYMBOLS, key="wl_select")
    with wl_col2:
        if st.button("Add"):
            add_to_watchlist(wl_symbol)
            st.rerun()

    if st.session_state.watchlist:
        for sym in st.session_state.watchlist:
            c1, c2 = st.columns([4, 1])
            c1.write(sym)
            if c2.button("Remove", key=f"rm_{sym}"):
                remove_from_watchlist(sym)
                st.rerun()
    else:
        st.write("No symbols in watchlist yet.")

    st.markdown("---")
    st.markdown(f"*{DISCLAIMER}*")


if __name__ == "__main__":
    main()
