# option_chain_unified.py
"""
Unified Option Chain + Algo Dashboard (SciPy-free)
Features:
- Market-maker & dynamic bid/ask quotes
- Synthetic liquidity provider behavior
- Black-Scholes Gre ek s (cdf via math.erf)
- Mispricing detector (>=20% above fair -> algo sell)
- Order book + FIFO matching engine + algo as counterparty
- Mini-brokerage positions + basic P/L
- Volatility shock simulator
- Delta-hedging simulation (simulated)
- Activity heatmap & arbitrage finder
"""

import streamlit as st
import pandas as pd
import numpy as np
import math
from datetime import datetime
import plotly.graph_objects as go

st.set_page_config(layout="wide", page_title="Option Chain Unified Dashboard")

# -------------------------
# Utility: normal pdf/cdf (no SciPy)
# -------------------------
def norm_pdf(x):
    return (1.0 / math.sqrt(2 * math.pi)) * math.exp(-0.5 * x * x)

def norm_cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))

# -------------------------
# Black-Scholes + Greeks (calls and puts)
# -------------------------
def bs_greeks(S, K, r, q, sigma, t, option_type="call"):
    """
    Returns dict: price, delta, vega (in price per 1 vol = not scaled), theta (per day)
    Uses math erf for cdf.
    t in years
    """
    if t <= 0:
        if option_type == "call":
            price = max(0.0, S - K)
            delta = 1.0 if S > K else 0.0
        else:
            price = max(0.0, K - S)
            delta = -1.0 if S < K else 0.0
        return {"price": float(price), "delta": float(delta), "vega": 0.0, "theta": 0.0}

    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * t) / (sigma * math.sqrt(t))
    d2 = d1 - sigma * math.sqrt(t)
    if option_type == "call":
        price = S * math.exp(-q * t) * norm_cdf(d1) - K * math.exp(-r * t) * norm_cdf(d2)
        delta = math.exp(-q * t) * norm_cdf(d1)
    else:
        price = K * math.exp(-r * t) * norm_cdf(-d2) - S * math.exp(-q * t) * norm_cdf(-d1)
        delta = -math.exp(-q * t) * norm_cdf(-d1)

    vega = S * math.exp(-q * t) * norm_pdf(d1) * math.sqrt(t)
    theta = - (S * norm_pdf(d1) * sigma * math.exp(-q * t)) / (2 * math.sqrt(t))
    # convert theta to per-day
    theta_day = theta / 365.0
    return {"price": float(price), "delta": float(delta), "vega": float(vega), "theta": float(theta_day)}

# -------------------------
# Session state init
# -------------------------
def init_state():
    if "S" not in st.session_state:
        st.session_state.S = 20000.0
    if "iv" not in st.session_state:
        st.session_state.iv = 0.30
    if "r" not in st.session_state:
        st.session_state.r = 0.06
    if "q" not in st.session_state:
        st.session_state.q = 0.0
    if "expiry_days" not in st.session_state:
        st.session_state.expiry_days = 30
    if "strikes" not in st.session_state:
        base = round(st.session_state.S / 100.0) * 100
        st.session_state.strikes = [base + i * 100 for i in range(-6, 7)]
    if "algo_quotes" not in st.session_state:
        # initialize algo quotes keyed by (type,strike)
        st.session_state.algo_quotes = {}
    if "order_book" not in st.session_state:
        st.session_state.order_book = {"bids": [], "asks": []}
    if "transactions" not in st.session_state:
        st.session_state.transactions = []
    if "positions" not in st.session_state:
        st.session_state.positions = {}  # key: user -> list of positions (dict)
    if "activity" not in st.session_state:
        st.session_state.activity = []
    if "next_oid" not in st.session_state:
        st.session_state.next_oid = 1

init_state()

def now_ts():
    return datetime.utcnow().isoformat()

def new_oid():
    oid = st.session_state.next_oid
    st.session_state.next_oid += 1
    return oid

# -------------------------
# Build chain + init algo quotes
# -------------------------
def build_chain():
    S = st.session_state.S
    r = st.session_state.r
    q = st.session_state.q
    sigma = st.session_state.iv
    t = max(st.session_state.expiry_days,1)/365.0
    rows = []
    for K in st.session_state.strikes:
        c = bs_greeks(S, K, r, q, sigma, t, "call")
        p = bs_greeks(S, K, r, q, sigma, t, "put")
        # init algo quote if not present
        kc = ("call", K)
        kp = ("put", K)
        # wider spreads for OTM / farther strike
        dist = abs(K - S)
        spread_factor = 0.02 + (dist / (S*2))
        # base spread proportional to price
        c_spread = max(1.0, round(c["price"] * spread_factor, 2))
        p_spread = max(1.0, round(p["price"] * spread_factor, 2))
        if kc not in st.session_state.algo_quotes:
            st.session_state.algo_quotes[kc] = {"bid": round(max(0.01, c["price"] - c_spread),2),
                                                "ask": round(c["price"] + c_spread,2)}
        if kp not in st.session_state.algo_quotes:
            st.session_state.algo_quotes[kp] = {"bid": round(max(0.01, p["price"] - p_spread),2),
                                                "ask": round(p["price"] + p_spread,2)}
        rows.append({
            "Strike": K,
            "Call FV": round(c["price"],2),
            "Call Δ": round(c["delta"],3),
            "Call Bid": st.session_state.algo_quotes[kc]["bid"],
            "Call Ask": st.session_state.algo_quotes[kc]["ask"],
            "Put FV": round(p["price"],2),
            "Put Δ": round(p["delta"],3),
            "Put Bid": st.session_state.algo_quotes[kp]["bid"],
            "Put Ask": st.session_state.algo_quotes[kp]["ask"],
        })
    df = pd.DataFrame(rows).sort_values("Strike")
    return df

# -------------------------
# Market-maker reaction logic
# -------------------------
def mm_outbid(side, strike, price, opt_type):
    key = (opt_type, strike)
    q = st.session_state.algo_quotes.get(key, {"bid":0.0,"ask":1e9})
    # human buy (side='buy') => if human price >= algo bid, algo raises bid above human
    if side == "buy":
        if price >= q["bid"]:
            q["bid"] = round(price + 1.0, 2)
    else:
        # human sell => if human price <= algo ask, algo lowers ask just below human
        if price <= q["ask"]:
            q["ask"] = round(max(0.01, price - 1.0), 2)
    st.session_state.algo_quotes[key] = q
    st.session_state.activity.append({"ts": now_ts(), "strike": strike, "type": opt_type, "action":"mm_adjust", "price": price})

# -------------------------
# Mispricing detector
# -------------------------
def mispricing(human_price, fair_price, factor=1.2):
    threshold = round(fair_price * factor, 2)
    return (human_price >= threshold, threshold)

# -------------------------
# Order book operations
# -------------------------
def place_order(user, side, opt_type, strike, price, qty=1, order_type="limit"):
    order = {
        "id": new_oid(), "user": user, "side": side, "opt_type": opt_type,
        "strike": int(strike), "price": float(price), "qty": int(qty), "time": now_ts(), "type": order_type
    }
    if side == "buy":
        st.session_state.order_book["bids"].append(order)
    else:
        st.session_state.order_book["asks"].append(order)
    st.session_state.activity.append({"ts": now_ts(), "strike": strike, "type": opt_type, "action":"order_placed", "side": side, "price": price})
    match_orders(opt_type, strike)
    return order

def match_orders(opt_type, strike):
    # FIFO simple matcher for same strike & opt_type
    bids = [o for o in st.session_state.order_book["bids"] if o["strike"]==strike and o["opt_type"]==opt_type]
    asks = [o for o in st.session_state.order_book["asks"] if o["strike"]==strike and o["opt_type"]==opt_type]
    bids = sorted(bids, key=lambda x: x["time"])
    asks = sorted(asks, key=lambda x: x["time"])
    key = (opt_type, strike)
    algo_q = st.session_state.algo_quotes.get(key, {"bid":0.0,"ask":1e9})

    # human-human match
    while bids and asks:
        b = bids[0]; a = asks[0]
        if b["price"] >= a["price"]:
            qty = min(b["qty"], a["qty"])
            trade_price = round((b["price"] + a["price"]) / 2.0, 2)
            execute_trade(b, a, trade_price, qty)
            b["qty"] -= qty; a["qty"] -= qty
            if b["qty"] == 0:
                st.session_state.order_book["bids"].remove(b)
            if a["qty"] == 0:
                st.session_state.order_book["asks"].remove(a)
            bids = [o for o in st.session_state.order_book["bids"] if o["strike"]==strike and o["opt_type"]==opt_type]
            asks = [o for o in st.session_state.order_book["asks"] if o["strike"]==strike and o["opt_type"]==opt_type]
            bids = sorted(bids, key=lambda x: x["time"])
            asks = sorted(asks, key=lambda x: x["time"])
        else:
            break

    # human vs algo
    bids = [o for o in st.session_state.order_book["bids"] if o["strike"]==strike and o["opt_type"]==opt_type]
    for b in bids[:]:
        # if human buy >= algo ask, algo sells at algo.ask
        if b["price"] >= algo_q["ask"]:
            qty = b["qty"]
            algo_order = {"id": 0, "user":"algo", "side":"sell", "opt_type": opt_type, "strike": strike, "price": algo_q["ask"], "qty": qty, "time": now_ts()}
            execute_trade(b, algo_order, algo_q["ask"], qty)
            st.session_state.order_book["bids"].remove(b)
            # after selling high, algo may widen ask aggressively (hostile reset)
            st.session_state.algo_quotes[key] = {"bid": round(max(0.01, algo_q["bid"]-2),2), "ask": round(max(algo_q["ask"]*1.5, algo_q["ask"]+20),2)}
            st.session_state.activity.append({"ts": now_ts(), "strike": strike, "type": opt_type, "action":"algo_sell_to_human", "price": algo_q["ask"]})

    asks = [o for o in st.session_state.order_book["asks"] if o["strike"]==strike and o["opt_type"]==opt_type]
    for a in asks[:]:
        # if human sell <= algo bid, algo buys at algo.bid
        if a["price"] <= algo_q["bid"]:
            qty = a["qty"]
            algo_order = {"id": 0, "user":"algo", "side":"buy", "opt_type": opt_type, "strike": strike, "price": algo_q["bid"], "qty": qty, "time": now_ts()}
            execute_trade(algo_order, a, algo_q["bid"], qty)
            st.session_state.order_book["asks"].remove(a)
            # after buying low, algo tightens quotes a bit
            st.session_state.algo_quotes[key] = {"bid": round(algo_q["bid"]+2,2), "ask": round(max(algo_q["ask"], algo_q["bid"]+5),2)}
            st.session_state.activity.append({"ts": now_ts(), "strike": strike, "type": opt_type, "action":"algo_buy_from_human", "price": algo_q["bid"]})

def execute_trade(buy_order, sell_order, price, qty):
    t = {"time": now_ts(), "strike": buy_order["strike"], "opt_type": buy_order["opt_type"], "buyer": buy_order["user"], "seller": sell_order["user"], "price": float(price), "qty": int(qty)}
    st.session_state.transactions.append(t)
    # update positions for non-algo users
    for side, user, sign in [("buyer", buy_order["user"], 1), ("seller", sell_order["user"], -1)]:
        if user == "algo":
            continue
        if user not in st.session_state.positions:
            st.session_state.positions[user] = []
        # find existing pos
        found = None
        for pos in st.session_state.positions[user]:
            if pos["opt_type"]==buy_order["opt_type"] and pos["strike"]==buy_order["strike"]:
                found=pos; break
        if found:
            # same direction?
            if sign * found["qty"] >= 0:
                # increasing or new same direction
                new_qty = found["qty"] + sign*qty
                if new_qty == 0:
                    st.session_state.positions[user].remove(found)
                else:
                    # update avg price for increases
                    if sign>0:
                        found["avg_price"] = (found["avg_price"]*found["qty"] + price*qty) / (found["qty"] + qty)
                    found["qty"] = new_qty
            else:
                # opposite direction => reduce/close
                new_qty = found["qty"] + sign*qty
                if new_qty == 0:
                    st.session_state.positions[user].remove(found)
                else:
                    found["qty"] = new_qty
        else:
            # new position record
            st.session_state.positions[user].append({"opt_type": buy_order["opt_type"], "strike": buy_order["strike"], "qty": sign*qty, "avg_price": float(price)})
    st.session_state.activity.append({"ts": now_ts(), "strike": buy_order["strike"], "type": buy_order["opt_type"], "action":"trade", "price": price, "qty": qty, "buyer": buy_order["user"], "seller": sell_order["user"]})

# -------------------------
# Delta hedge (simple simulation for last algo sell)
# -------------------------
def delta_hedge(strike, opt_type):
    # find last transaction where algo was seller to a human at that strike
    txs = [t for t in st.session_state.transactions if t["strike"]==strike and t["opt_type"]==opt_type and t["seller"]=="algo"]
    if not txs:
        return None
    last = txs[-1]
    qty = last["qty"]
    # compute current delta
    t = max(st.session_state.expiry_days,1)/365.0
    g = bs_greeks(st.session_state.S, strike, st.session_state.r, st.session_state.q, st.session_state.iv, t, opt_type)
    delta = g["delta"]
    hedge_qty = round(delta * qty, 4)
    st.session_state.activity.append({"ts": now_ts(), "strike": strike, "type": opt_type, "action":"delta_hedge", "delta": delta, "hedge_qty": hedge_qty})
    return {"delta": delta, "hedge_qty": hedge_qty}

# -------------------------
# UI - Sidebar controls
# -------------------------
st.sidebar.header("Market Controls")
st.sidebar.number_input("Underlying (S)", min_value=1.0, value=st.session_state.S, key="S")
st.sidebar.slider("Implied Volatility (annual)", 0.01, 2.0, float(st.session_state.iv), step=0.01, key="iv")
st.sidebar.number_input("Expiry (days)", min_value=1, max_value=365, value=int(st.session_state.expiry_days), key="expiry_days")
st.sidebar.number_input("Risk-free rate r", min_value=0.0, max_value=0.5, value=float(st.session_state.r), step=0.001, key="r")
st.sidebar.number_input("Dividend yield q", min_value=0.0, max_value=0.5, value=float(st.session_state.q), step=0.001, key="q")
if st.sidebar.button("Rebuild strikes"):
    base = round(st.session_state.S / 100) * 100
    st.session_state.strikes = [base + i * 100 for i in range(-6,7)]
    st.experimental_rerun()

# build chain
chain_df = build_chain()

# -------------------------
# Layout: three columns
# -------------------------
st.title("Option Chain Unified Dashboard")
left, middle, right = st.columns([1.2, 1, 1.2])

# LEFT: option chain, algo quote editor, synthetic liquidity
with left:
    st.subheader("Option Chain (Calls & Puts)")
    st.dataframe(chain_df, height=350, use_container_width=True)
    st.markdown("**Algo Quotes (editable)**")
    # show quotes and let user edit in a small table
    q_rows = []
    for k,v in st.session_state.algo_quotes.items():
        q_rows.append({"opt_type": k[0], "strike": k[1], "bid": v["bid"], "ask": v["ask"]})
    qdf = pd.DataFrame(q_rows).sort_values(["strike","opt_type"])
    edited = st.experimental_data_editor(qdf, num_rows="never", use_container_width=True)
    if st.button("Apply Algo Quote Edits"):
        for _, r in edited.iterrows():
            st.session_state.algo_quotes[(r["opt_type"], int(r["strike"]))] = {"bid": float(r["bid"]), "ask": float(r["ask"])}
        st.success("Algo quotes updated.")

    st.markdown("---")
    st.subheader("Synthetic Liquidity Simulator")
    spread_tightness = st.slider("Spread tightness (lower → tighter)", 0.5, 5.0, 1.0, step=0.1)
    if st.button("Apply Synthetic Liquidity Change"):
        for k in st.session_state.algo_quotes.keys():
            bid = st.session_state.algo_quotes[k]["bid"]
            ask = st.session_state.algo_quotes[k]["ask"]
            dist = abs(k[1] - st.session_state.S)
            factor = 1 + (dist/1000.0) * spread_tightness
            st.session_state.algo_quotes[k]["bid"] = round(max(0.01, bid / factor), 2)
            st.session_state.algo_quotes[k]["ask"] = round(ask * factor, 2)
        st.success("Applied synthetic liquidity change.")

# MIDDLE: order entry, matching, mispricing detector
with middle:
    st.subheader("Order Entry & Matching Engine")
    with st.form("order_form"):
        user = st.text_input("User name", value="trader_1")
        opt_type = st.selectbox("Option type", ["call","put"])
        strike = st.selectbox("Strike", st.session_state.strikes)
        side = st.selectbox("Side", ["buy","sell"])
        price = st.number_input("Price (₹)", min_value=0.01, value=10.0, step=0.5)
        qty = st.number_input("Quantity", min_value=1, value=1, step=1)
        submit = st.form_submit_button("Place Order")
    if submit:
        # compute fair price
        t = max(st.session_state.expiry_days,1)/365.0
        fv = bs_greeks(st.session_state.S, strike, st.session_state.r, st.session_state.q, st.session_state.iv, t, opt_type)["price"]
        is_mis, thresh = mispricing(price, fv, 1.2)
        if is_mis:
            st.warning(f"Order price >= 20% above fair value (threshold {thresh:.2f}). Algo may sell to buyer aggressively.")
        mm_outbid(side, strike, price, opt_type)
        o = place_order(user, side, opt_type, strike, price, qty)
        st.success(f"Placed order id {o['id']} for {user}: {side} {opt_type} {strike} @ {price} x{qty}")

    st.markdown("**Order Book (Top)**")
    bids_df = pd.DataFrame(st.session_state.order_book["bids"])
    asks_df = pd.DataFrame(st.session_state.order_book["asks"])
    if not bids_df.empty:
        st.write("Top Bids")
        st.dataframe(bids_df.sort_values("price", ascending=False).head(10))
    else:
        st.write("No bids")
    if not asks_df.empty:
        st.write("Top Asks")
        st.dataframe(asks_df.sort_values("price", ascending=True).head(10))
    else:
        st.write("No asks")

# RIGHT: transactions, positions, hedging
with right:
    st.subheader("Transactions & Positions")
    tx_df = pd.DataFrame(st.session_state.transactions)
    if not tx_df.empty:
        st.dataframe(tx_df.tail(10))
    else:
        st.write("No transactions yet.")
    st.markdown("**User Positions**")
    if st.session_state.positions:
        # flatten positions for view
        rows = []
        for user, poss in st.session_state.positions.items():
            for p in poss:
                rows.append({"user": user, "opt_type": p["opt_type"], "strike": p["strike"], "qty": p["qty"], "avg_price": p["avg_price"]})
        st.dataframe(pd.DataFrame(rows))
    else:
        st.write("No positions yet.")

    if st.button("Run delta hedge (last algo sale)"):
        if st.session_state.transactions:
            last = st.session_state.transactions[-1]
            hed = delta_hedge(last["strike"], last["opt_type"])
            if hed:
                st.success(f"Algo delta-hedged {hed['hedge_qty']} underlying units (delta {hed['delta']:.4f}) for strike {last['strike']}.")
            else:
                st.info("No recent trade where algo sold to human.")

# BOTTOM: Greeks, IV shock, heatmap, arbitrage finder
st.markdown("---")
colA, colB = st.columns([1.3,1])

with colA:
    st.subheader("Greeks & IV Shock")
    strike_for_greeks = st.selectbox("Choose strike for Greeks", st.session_state.strikes, key="greek_strike")
    t = max(st.session_state.expiry_days,1)/365.0
    gcall = bs_greeks(st.session_state.S, strike_for_greeks, st.session_state.r, st.session_state.q, st.session_state.iv, t, "call")
    gput  = bs_greeks(st.session_state.S, strike_for_greeks, st.session_state.r, st.session_state.q, st.session_state.iv, t, "put")
    st.metric("Call Fair Value", f"₹{gcall['price']:.2f}")
    st.write("Call Greeks:", {"delta": round(gcall["delta"],4), "vega": round(gcall["vega"],4), "theta/day": round(gcall["theta"],6)})
    st.write("Put Greeks:", {"delta": round(gput["delta"],4), "vega": round(gput["vega"],4), "theta/day": round(gput["theta"],6)})

    st.markdown("**IV Shock**")
    shock_pct = st.slider("IV shock % (apply to current IV)", -50, 200, 0, step=5)
    shocked_iv = max(0.01, st.session_state.iv * (1+shock_pct/100.0))
    shocked = bs_greeks(st.session_state.S, strike_for_greeks, st.session_state.r, st.session_state.q, shocked_iv, t, "call")
    st.write(f"Shocked IV: {shocked_iv:.2%} → Call FV: ₹{shocked['price']:.2f}")
    if st.button("Apply shocked IV globally"):
        st.session_state.iv = shocked_iv
        st.experimental_rerun()

with colB:
    st.subheader("Activity Heatmap & Arbitrage Finder")
    act_df = pd.DataFrame(st.session_state.activity)
    if not act_df.empty:
        heat = act_df.groupby(["strike","action"]).size().unstack(fill_value=0)
        heat = heat.reindex(index=sorted(heat.index))
        fig = go.Figure(data=go.Heatmap(z=heat.values, x=list(heat.columns), y=list(heat.index)))
        fig.update_layout(height=300, xaxis_title="Action", yaxis_title="Strike")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.write("No activity yet.")

    # simple arbitrage finder
    suspicious = []
    for o in st.session_state.order_book["bids"] + st.session_state.order_book["asks"]:
        fv = bs_greeks(st.session_state.S, o["strike"], st.session_state.r, st.session_state.q, st.session_state.iv, t, o["opt_type"])["price"]
        if o["side"]=="buy" and o["price"] > fv * 1.05:
            suspicious.append({**o, "fv": round(fv,2), "label":"buy_above_fv"})
        if o["side"]=="sell" and o["price"] < fv * 0.95:
            suspicious.append({**o, "fv": round(fv,2), "label":"sell_below_fv"})
    if suspicious:
        st.write("Suspicious Orders (simple rules):")
        st.dataframe(pd.DataFrame(suspicious))
    else:
        st.write("No simple arbitrage detected.")

# Footer quick actions
st.markdown("---")
c1, c2, c3 = st.columns(3)
with c1:
    if st.button("Reset Orders & Positions"):
        st.session_state.order_book = {"bids": [], "asks": []}
        st.session_state.positions = {}
        st.session_state.transactions = []
        st.session_state.activity = []
        st.success("Reset done.")
with c2:
    if st.button("Reset Algo Quotes to Fair"):
        t = max(st.session_state.expiry_days,1)/365.0
        for K in st.session_state.strikes:
            fv_call = bs_greeks(st.session_state.S, K, st.session_state.r, st.session_state.q, st.session_state.iv, t, "call")["price"]
            fv_put  = bs_greeks(st.session_state.S, K, st.session_state.r, st.session_state.q, st.session_state.iv, t, "put")["price"]
            st.session_state.algo_quotes[("call",K)] = {"bid": round(max(0.01, fv_call*0.8),2), "ask": round(fv_call*1.2+1,2)}
            st.session_state.algo_quotes[("put",K)]  = {"bid": round(max(0.01, fv_put*0.8),2), "ask": round(fv_put*1.2+1,2)}
        st.success("Algo quotes reset to fair-based levels.")
with c3:
    if st.button("Export Transactions CSV"):
        df = pd.DataFrame(st.session_state.transactions)
        if df.empty:
            st.info("No transactions to export.")
        else:
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button("Download transactions.csv", data=csv, file_name="transactions.csv", mime="text/csv")

st.caption("Built for demo — extend matching rules, add persistence, or integrate a real-time feed as next steps.")
