"""
RoboWise PK - Shariah-aware Robo-Advisory Prototype

"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="RoboWise PK", page_icon="📈", layout="wide")

# ----------------------------------------------------------------------
# 1. MODEL DATA (assumed, illustrative figures - PKR, nominal)
# ----------------------------------------------------------------------
ASSETS = ["Equities", "Fixed Income", "Money Market", "Gold", "REITs"]
EXP_RET = np.array([0.16, 0.12, 0.105, 0.10, 0.11])  # expected annual return
VOL = np.array([0.28, 0.04, 0.01, 0.16, 0.12])       # annual volatility
CORR = np.array([
    [1.0, 0.1, 0.0, 0.0, 0.6],
    [0.1, 1.0, 0.5, 0.0, 0.2],
    [0.0, 0.5, 1.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 1.0, 0.1],
    [0.6, 0.2, 0.0, 0.1, 1.0],
])
COV = np.outer(VOL, VOL) * CORR

# level -> (name, persona, target weights % in ASSETS order)
LEVELS = {
    1: ("Conservative", "The Cautious Saver", [10, 45, 35, 10, 0]),
    2: ("Moderately Conservative", "The Steady Planner", [25, 40, 20, 10, 5]),
    3: ("Balanced", "The Balanced Builder", [40, 30, 10, 10, 10]),
    4: ("Growth", "The Growth Seeker", [55, 20, 5, 10, 10]),
    5: ("Aggressive", "The Bold Pioneer", [70, 10, 0, 10, 10]),
}

PRODUCTS = {  # asset -> (Shariah option, Conventional option)
    "Equities": ("Islamic equity fund / KMI-30 tracker", "Equity fund / KSE-100 index fund"),
    "Fixed Income": ("Sukuk / Islamic income fund", "Government bonds (PIBs) / income fund"),
    "Money Market": ("Islamic money market fund", "Money market fund / T-Bills"),
    "Gold": ("Gold (physical or gold fund)", "Gold (physical or gold fund)"),
    "REITs": ("Shariah-screened REIT", "Listed REIT"),
}

STRESS = {  # scenario -> shock % per asset
    "Market crash": [-30, -3, 0, 10, -15],
    "Interest-rate surge": [-10, -5, 1, 0, -8],
    "Rupee devaluation": [5, -2, 0, 20, 5],
}


# ----------------------------------------------------------------------
# 2. HELPER FUNCTIONS
# ----------------------------------------------------------------------
def portfolio_stats(w):
    """Expected return, volatility and 95% one-year loss for weights w (fractions)."""
    ret = float(w @ EXP_RET)
    vol = float(np.sqrt(w @ COV @ w))
    loss95 = max(0.0, -(ret - 1.645 * vol))
    return ret, vol, loss95


def fmt(x):
    return f"Rs {x:,.0f}"


def monte_carlo(start, monthly, years, ret, vol, n=2000, seed=42):
    """Simulate yearly balances; returns array (n, years+1)."""
    rng = np.random.default_rng(seed)
    r = np.clip(rng.normal(ret, vol, (n, years)), -0.6, None)
    bal = np.zeros((n, years + 1))
    bal[:, 0] = start
    for t in range(years):
        bal[:, t + 1] = bal[:, t] * (1 + r[:, t]) + monthly * 12 * (1 + r[:, t] / 2)
    return bal


# ----------------------------------------------------------------------
# 3. SIDEBAR - USER INPUTS
# ----------------------------------------------------------------------
st.sidebar.title("📝 Your Profile")
name = st.sidebar.text_input("Name (optional)", "Guest")

with st.sidebar.expander("1. About you", expanded=True):
    age = st.number_input("Age (18 to 60)", 18, 60, 28)
    income_status = st.selectbox("Income status", [
        "Stable (salaried / fixed income)",
        "Moderate (some variation)",
        "Irregular (freelance / business / gig)"])
    income = st.number_input("Monthly income (Rs)", 0, 5_000_000, 100_000, 5_000)
    monthly_inv = st.number_input("Monthly amount to invest (Rs)", 0, 5_000_000, 15_000, 1_000)
    emergency = st.slider("Emergency fund (months of expenses saved)", 0, 12, 3)
    dependents = st.slider("Number of dependents", 0, 6, 1)
    debt_pct = st.slider("Debt payments (% of income)", 0, 70, 15)

with st.sidebar.expander("2. Goal and time horizon", expanded=True):
    goal = st.selectbox("Investment goal", [
        "Retirement / pension plan",
        "Pre-retirement wealth building (while working)",
        "Child education",
        "Buy a house",
        "Emergency / short-term savings",
        "General investor (just exploring my persona)"])
    years = st.slider("Investment period (years)", 1, 40, 10)
    if goal.startswith("Retirement"):
        st.caption(f"Years until age 60: {max(60 - age, 0)}")
    horizon = "Short-term" if years < 3 else ("Medium-term" if years <= 7 else "Long-term")
    st.info(f"Time horizon: **{horizon}**")
    target_amt = st.number_input("Target amount in today's money (Rs, optional)", 0, 1_000_000_000, 5_000_000, 100_000)

with st.sidebar.expander("3. Risk appetite quiz", expanded=True):
    q1 = st.selectbox("Which statement describes you best?", {
        "Protect my capital, no losses": 1,
        "Mostly safe, small ups and downs are okay": 2,
        "Balance between safety and growth": 3,
        "Growth matters, I can handle big swings": 4,
        "Maximum growth, I accept large losses": 5}.keys())
    q2 = st.selectbox("If your portfolio fell 20% in a month you would...", [
        "Sell everything", "Sell some", "Hold and wait", "Buy more"])
    q3 = st.selectbox("Investment experience", [
        "None", "Less than 1 year", "1 to 3 years", "More than 3 years"])
    q4 = st.slider("Maximum loss you can accept in one year (%)", 5, 40, 15)
    q5 = st.selectbox("What matters most?", [
        "Safety of capital", "Regular stable income", "Balanced mix", "Long-term growth"])

with st.sidebar.expander("4. Preference and current portfolio"):
    pref = st.radio("Securities preference", ["Shariah-compliant", "Conventional", "Both"])
    has_port = st.checkbox("I already have investments", value=True)
    port_value = st.number_input("Current portfolio value (Rs)", 0, 1_000_000_000, 500_000, 50_000)
    cur_in = []
    defaults = [60, 5, 20, 10, 5]
    cols = st.columns(2)
    for i, a in enumerate(ASSETS):
        cur_in.append(cols[i % 2].number_input(f"{a} %", 0, 100, defaults[i], key=f"cur_{a}"))

# basic input validation
if monthly_inv > income:
    st.sidebar.error("Monthly investment cannot exceed monthly income.")
    st.stop()

# ----------------------------------------------------------------------
# 4. RISK SCORE CALCULATION
# ----------------------------------------------------------------------
q1_pts = {"Protect my capital, no losses": 1, "Mostly safe, small ups and downs are okay": 2,
          "Balance between safety and growth": 3, "Growth matters, I can handle big swings": 4,
          "Maximum growth, I accept large losses": 5}[q1]
q2_pts = {"Sell everything": 1, "Sell some": 2, "Hold and wait": 4, "Buy more": 5}[q2]
q3_pts = {"None": 1, "Less than 1 year": 2, "1 to 3 years": 4, "More than 3 years": 5}[q3]
q4_pts = 1 if q4 <= 5 else 2 if q4 <= 10 else 3 if q4 <= 20 else 4 if q4 <= 30 else 5
q5_pts = {"Safety of capital": 1, "Regular stable income": 2, "Balanced mix": 3, "Long-term growth": 5}[q5]
tolerance = (q1_pts + q2_pts + q3_pts + q4_pts + q5_pts - 5) / 20 * 100  # willingness

cap_age = 100 - (age - 18) / 42 * 80
cap_income = 90 if income_status.startswith("Stable") else 60 if income_status.startswith("Moderate") else 35
cap_horizon = min(years, 20) / 20 * 100
cap_emerg = min(emergency, 6) / 6 * 100
cap_dep = max(100 - dependents * 20, 10)
cap_debt = 100 - min(debt_pct, 60) / 60 * 100
capacity = (0.20 * cap_age + 0.20 * cap_income + 0.25 * cap_horizon
            + 0.15 * cap_emerg + 0.10 * cap_dep + 0.10 * cap_debt)  # ability

# Final score: blend of willingness and ability, never far above ability
score = min(0.5 * tolerance + 0.5 * capacity, capacity + 10)
level = min(5, int(score // 20) + 1)
cap_level = 2 if years < 3 else (4 if years <= 7 else 5)  # short horizons limit risk
capped = level > cap_level
level = min(level, cap_level)
lvl_name, persona, target_pct = LEVELS[level]
target_w = np.array(target_pct) / 100

# current portfolio
if has_port and sum(cur_in) > 0:
    cur_w = np.array(cur_in, dtype=float) / sum(cur_in)
else:
    cur_w = target_w.copy()
t_ret, t_vol, t_loss = portfolio_stats(target_w)
c_ret, c_vol, c_loss = portfolio_stats(cur_w)
drift = float(np.abs(cur_w - target_w).sum() / 2 * 100)
max_w = float(cur_w.max() * 100)

# zone classification
if c_loss > q4 / 100 or drift > 25 or c_vol > t_vol * 1.35 or max_w > 70:
    zone, zone_color = "DANGER", "red"
elif drift > 10 or c_vol > t_vol * 1.15 or c_vol < t_vol * 0.6 or max_w > 55:
    zone, zone_color = "CAUTION", "orange"
else:
    zone, zone_color = "SAFE", "green"

# ----------------------------------------------------------------------
# 5. MAIN PAGE
# ----------------------------------------------------------------------
st.title("📈 RoboWise PK")
st.markdown("**Smart, Shariah-aware investing for every Pakistani.** "
            "A robo-advisor that profiles your risk, builds your portfolio and keeps it on track.")

tabs = st.tabs(["🏠 Dashboard", "🎯 Risk Score", "💼 Portfolio & Advice",
                "⚖️ Rebalance & Stress Test", "📊 Growth Projection", "💰 Revenue Simulation", "ℹ️ About"])

# ---------------- TAB 1: DASHBOARD ----------------
with tabs[0]:
    st.subheader(f"{name}, you are {persona}")
    m = st.columns(5)
    m[0].metric("Risk score", f"{score:.0f}/100")
    m[1].metric("Risk level", f"{level} - {lvl_name}")
    m[2].metric("Time horizon", horizon)
    m[3].metric("Expected return", f"{t_ret*100:.1f}%")
    m[4].metric("Portfolio zone", zone)
    if capped:
        st.info(f"Your score suggested a higher level, but a {horizon.lower()} horizon limits risk to level {cap_level}.")

    g1, g2 = st.columns(2)
    gauge = go.Figure(go.Indicator(
        mode="gauge+number", value=score, title={"text": "Risk Score"},
        gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#1f77b4"},
               "steps": [{"range": [0, 20], "color": "#d4edda"}, {"range": [20, 40], "color": "#c3e6cb"},
                         {"range": [40, 60], "color": "#fff3cd"}, {"range": [60, 80], "color": "#ffe0b2"},
                         {"range": [80, 100], "color": "#f8d7da"}]}))
    gauge.update_layout(height=300, margin=dict(t=60, b=10))
    g1.plotly_chart(gauge, use_container_width=True)

    labels = ["Risk tolerance", "Age", "Income stability", "Time horizon", "Emergency fund", "Dependents", "Debt load"]
    vals = [tolerance, cap_age, cap_income, cap_horizon, cap_emerg, cap_dep, cap_debt]
    radar = go.Figure(go.Scatterpolar(r=vals + [vals[0]], theta=labels + [labels[0]], fill="toself"))
    radar.update_layout(polar=dict(radialaxis=dict(range=[0, 100])), height=300,
                        margin=dict(t=30, b=10), title="Your investor profile")
    g2.plotly_chart(radar, use_container_width=True)

    bar = go.Figure([go.Bar(name="Current", x=ASSETS, y=cur_w * 100),
                     go.Bar(name="Recommended", x=ASSETS, y=target_w * 100)])
    bar.update_layout(barmode="group", title="Current vs recommended allocation (%)", height=320)
    st.plotly_chart(bar, use_container_width=True)

    summary = pd.DataFrame({"Item": ["Name", "Age", "Income status", "Goal", "Horizon (years)", "Risk score",
                                     "Risk level", "Persona", "Preference", "Portfolio zone"],
                            "Value": [name, age, income_status, goal, years, round(score), lvl_name, persona, pref, zone]})
    st.download_button("⬇️ Download my summary (CSV)", summary.to_csv(index=False), "robowise_summary.csv")

# ---------------- TAB 2: RISK SCORE ----------------
with tabs[1]:
    st.subheader("How your risk score is calculated")
    st.write("Your score blends **willingness** (quiz) and **ability** (financial situation) to take risk, "
             "50% each, and is never allowed to exceed your ability by more than 10 points.")
    c1, c2 = st.columns(2)
    c1.metric("Risk tolerance (willingness)", f"{tolerance:.0f}/100")
    c2.metric("Risk capacity (ability)", f"{capacity:.0f}/100")
    comp = pd.DataFrame({
        "Factor": ["Age", "Income stability", "Time horizon", "Emergency fund", "Dependents", "Debt load"],
        "Score (0-100)": [cap_age, cap_income, cap_horizon, cap_emerg, cap_dep, cap_debt],
        "Weight in capacity": ["20%", "20%", "25%", "15%", "10%", "10%"]}).round(0)
    st.dataframe(comp, hide_index=True, use_container_width=True)
    st.markdown("**Five risk levels**")
    lv = pd.DataFrame([{"Level": k, "Name": v[0], "Persona": v[1], "Score range": f"{(k-1)*20}-{k*20}",
                        "Equities %": v[2][0]} for k, v in LEVELS.items()])
    st.dataframe(lv, hide_index=True, use_container_width=True)
    st.success(f"Result: score {score:.0f} - Level {level} ({lvl_name}) - {persona}")

# ---------------- TAB 3: PORTFOLIO & ADVICE ----------------
with tabs[2]:
    st.subheader(f"Recommended portfolio: {lvl_name}")
    rows = []
    for i, a in enumerate(ASSETS):
        if target_pct[i] == 0:
            continue
        sh, cv = PRODUCTS[a]
        prod = sh if pref == "Shariah-compliant" else cv if pref == "Conventional" else \
            (sh if sh == cv else f"{sh} / {cv} (50:50)")
        rows.append({"Asset class": a, "Target %": target_pct[i],
                     "Amount (Rs)": f"{target_pct[i]/100*max(port_value, 1):,.0f}", "Suggested product type": prod})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    if pref != "Conventional":
        st.caption("Shariah note: choose funds screened by a recognised Shariah board and remember dividend "
                   "purification (tazkiyah) where required.")

    st.subheader("Portfolio risk check")
    k = st.columns(4)
    k[0].metric("Current volatility", f"{c_vol*100:.1f}%", f"target {t_vol*100:.1f}%", delta_color="off")
    k[1].metric("Bad-year loss (95%)", f"{c_loss*100:.1f}%", f"your limit {q4}%", delta_color="off")
    k[2].metric("Drift from target", f"{drift:.1f} pp")
    k[3].metric("Largest holding", f"{max_w:.0f}%")
    if zone == "SAFE":
        st.success("🟢 SAFE ZONE - your portfolio matches your risk profile. Keep investing regularly and review every 6 months.")
    elif zone == "CAUTION":
        st.warning("🟠 CAUTION ZONE - your portfolio is drifting from your profile. Rebalance soon and avoid adding to the overweight asset.")
    else:
        st.error("🔴 DANGER ZONE - your portfolio carries more risk than you can handle. Rebalance now (see next tab).")
    tips = []
    if c_vol > t_vol * 1.15:
        tips.append("Your portfolio is riskier than recommended. Shift money from equities to fixed income or money market.")
    if c_vol < t_vol * 0.6:
        tips.append("Your portfolio is much safer than your goal needs. Inflation may erode returns, so consider adding growth assets gradually.")
    if max_w > 55:
        tips.append("One asset class holds over 55% of your portfolio. Diversify to reduce concentration risk.")
    if c_loss > q4 / 100:
        tips.append("A bad year could exceed the loss you said you can accept.")
    if emergency < 3:
        tips.append("Build an emergency fund of 3 to 6 months before taking more investment risk.")
    if debt_pct > 40:
        tips.append("High debt payments reduce your risk capacity. Reduce expensive debt first.")
    tips.append("Use monthly SIP-style investing to average your purchase price.")
    for t in tips:
        st.write("• " + t)

    st.subheader("Goal-based guidance")
    goal_tips = {
        "Retirement": "Long horizons suit growth assets early; shift gradually to income assets ~5 years before retirement. Check voluntary pension scheme (VPS) benefits with SECP/FBR.",
        "Pre-retirement": "Keep building growth exposure while earning, and review risk every year as retirement nears.",
        "Child": "Match the investment date to the school/university date and de-risk 2 years before.",
        "Buy": "Keep the down-payment money in lower-risk assets as the purchase date approaches.",
        "Emergency": "Capital safety and quick access matter more than returns.",
        "General": "Use this tool to explore how your answers change your persona."}
    st.info(next(v for key, v in goal_tips.items() if goal.startswith(key)))

# ---------------- TAB 4: REBALANCE & STRESS ----------------
with tabs[3]:
    st.subheader("Rebalancing plan")
    reb = pd.DataFrame({"Asset class": ASSETS, "Current %": (cur_w * 100).round(1),
                        "Target %": target_pct})
    reb["Gap (pp)"] = (reb["Target %"] - reb["Current %"]).round(1)
    reb["Action"] = reb["Gap (pp)"].apply(lambda g: "BUY" if g > 3 else "SELL" if g < -3 else "HOLD")
    reb["Amount (Rs)"] = (reb["Gap (pp)"] / 100 * port_value).round(0).abs().map("{:,.0f}".format)
    st.dataframe(reb, hide_index=True, use_container_width=True)
    if zone == "SAFE":
        st.success("No urgent rebalancing needed. Review at your next 6-month check.")
    else:
        st.write("**How to rebalance:** (1) Sell the overweight assets first, (2) buy the underweight assets, "
                 "(3) use new monthly contributions to buy underweight assets to cut transaction costs, "
                 "(4) set a rule: rebalance every 6 months or when any asset drifts more than 5 points.")

    st.subheader("Stress test: what if markets move against you?")
    sc = []
    for s, shock in STRESS.items():
        impact = float(cur_w @ np.array(shock))
        sc.append({"Scenario": s, "Impact %": round(impact, 1),
                   "Impact (Rs)": round(impact / 100 * port_value)})
    scdf = pd.DataFrame(sc)
    fig = go.Figure(go.Bar(x=scdf["Scenario"], y=scdf["Impact %"],
                           marker_color=["red" if v < 0 else "green" for v in scdf["Impact %"]]))
    fig.update_layout(title="Estimated portfolio impact (%)", height=300)
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(scdf, hide_index=True, use_container_width=True)
    st.caption("Shock sizes are assumed for teaching purposes.")

# ---------------- TAB 5: GROWTH PROJECTION ----------------
with tabs[4]:
    st.subheader("Growth projection (2,000 simulated futures)")
    inflation = st.slider("Assumed inflation (%)", 0.0, 20.0, 8.0, 0.5) / 100
    real_view = st.checkbox("Show in today's money (inflation-adjusted)", value=True)
    sims = monte_carlo(port_value, monthly_inv, years, t_ret, t_vol)
    deflator = (1 + inflation) ** np.arange(years + 1)
    shown = sims / deflator if real_view else sims
    p10, p50, p90 = np.percentile(shown, [10, 50, 90], axis=0)
    x = list(range(years + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=p90, name="Good case (90th)", line=dict(color="green")))
    fig.add_trace(go.Scatter(x=x, y=p50, name="Median", line=dict(color="blue", width=3)))
    fig.add_trace(go.Scatter(x=x, y=p10, name="Bad case (10th)", line=dict(color="red"),
                             fill="tonexty", fillcolor="rgba(150,150,150,0.1)"))
    fig.update_layout(xaxis_title="Years", yaxis_title="Portfolio value (Rs)", height=380)
    st.plotly_chart(fig, use_container_width=True)
    invested = port_value + monthly_inv * 12 * years
    r = st.columns(3)
    r[0].metric("Total you invest", fmt(invested))
    r[1].metric("Median (nominal)", fmt(np.median(sims[:, -1])))
    r[2].metric("Median (today's money)", fmt(np.median(sims[:, -1] / deflator[-1])))
    if target_amt > 0:
        prob = float(np.mean(sims[:, -1] / deflator[-1] >= target_amt)) * 100
        st.metric(f"Chance of reaching {fmt(target_amt)} (today's money)", f"{prob:.0f}%")
        if prob < 50:
            st.warning("Your chance is below 50%. Consider investing more each month, extending the period, or lowering the target.")
    if goal.startswith("Retirement"):
        corpus_real = np.median(sims[:, -1] / deflator[-1])
        st.info(f"Estimated pension (4% yearly withdrawal rule, today's money): about {fmt(corpus_real*0.04/12)} per month.")
    zk = st.number_input("Zakat nisab value (Rs, editable assumption)", 0, 100_000_000, 600_000, 10_000)
    wealth = port_value
    if wealth >= zk:
        st.caption(f"Zakat estimate (2.5% of current portfolio, if held one lunar year): {fmt(wealth*0.025)}")
    else:
        st.caption("Your current portfolio is below the nisab you entered, so Zakat may not apply.")

# ---------------- TAB 6: REVENUE SIMULATION ----------------
with tabs[5]:
    st.subheader("How RoboWise PK earns money")
    st.write("Revenue streams: (1) management fee on assets, (2) fund-distribution commission, "
             "(3) premium subscription for advanced features.")
    a, b, c = st.columns(3)
    users1 = a.number_input("Users in Year 1", 100, 1_000_000, 5000, 500)
    growth = a.slider("Yearly user growth (%)", 0, 300, 100)
    avg_aum = b.number_input("Average portfolio per user (Rs)", 10_000, 50_000_000, 300_000, 10_000)
    fee = b.slider("Management fee (% of assets)", 0.25, 2.0, 0.75, 0.05)
    comm = b.slider("Distribution commission (% of assets)", 0.0, 1.0, 0.30, 0.05)
    share = c.slider("Premium subscribers (%)", 0, 50, 10)
    price = c.number_input("Premium price (Rs / month)", 0, 10_000, 500, 100)
    var_cost = c.number_input("Variable cost per user / year (Rs)", 0, 50_000, 1800, 100)
    fixed = a.number_input("Fixed costs per year (Rs)", 0, 1_000_000_000, 6_000_000, 500_000)

    rows = []
    for y in range(1, 4):
        u = users1 * (1 + growth / 100) ** (y - 1)
        r_fee, r_comm = u * avg_aum * fee / 100, u * avg_aum * comm / 100
        r_sub = u * share / 100 * price * 12
        rev = r_fee + r_comm + r_sub
        cost = fixed + u * var_cost
        rows.append({"Year": y, "Users": u, "Management fee": r_fee, "Commission": r_comm,
                     "Subscriptions": r_sub, "Total revenue": rev, "Total costs": cost, "Profit": rev - cost})
    rev_df = pd.DataFrame(rows)
    show = rev_df.copy()
    for col in show.columns[1:]:
        show[col] = show[col].map("{:,.0f}".format)
    st.dataframe(show, hide_index=True, use_container_width=True)
    fig = go.Figure([go.Bar(name="Revenue", x=rev_df["Year"], y=rev_df["Total revenue"]),
                     go.Bar(name="Costs", x=rev_df["Year"], y=rev_df["Total costs"])])
    fig.update_layout(barmode="group", title="Revenue vs costs (Rs)", xaxis=dict(dtick=1), height=320)
    st.plotly_chart(fig, use_container_width=True)

    rev_user = avg_aum * (fee + comm) / 100 + share / 100 * price * 12
    margin = rev_user - var_cost
    be = fixed / margin if margin > 0 else float("inf")
    z = st.columns(3)
    z[0].metric("Average revenue per user / year", fmt(rev_user))
    z[1].metric("Contribution per user / year", fmt(margin))
    z[2].metric("Break-even users", "n/a" if be == float("inf") else f"{be:,.0f}")
    st.caption(f"Your own portfolio would generate about {fmt(port_value*(fee+comm)/100)} per year in fees for the platform.")

# ---------------- TAB 7: ABOUT ----------------
with tabs[6]:
    st.subheader("About RoboWise PK")
    st.write("**Fintech model:** Robo-advisory and wealth tech.")
    st.write("**Flow:** profile -> risk score -> risk level -> portfolio -> risk check -> rebalance -> projection.")
    st.write("**Assumptions:** returns, volatilities, correlations, stress shocks and fees are illustrative "
             "assumptions, not forecasts. Simulated numbers only; no real personal data is stored.")
  
