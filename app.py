import json
import pandas as pd
import plotly.express as px
import streamlit as st
from churn.data import CATEGORIES, FEATURES, NUMERIC
from churn.model import ARTIFACTS, load_model, predict, explain, recommendations

st.set_page_config(page_title="Churn Intelligence", page_icon="📊", layout="wide")
st.title("Customer Churn Intelligence")
st.caption("Prioritize retention outreach using predicted risk and transparent explanations.")
@st.cache_resource
def get_model():
    return load_model()
model = get_model()
report = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
examples = pd.read_json(ARTIFACTS / "examples.json")
st.sidebar.header("Scenario controls")
threshold = st.sidebar.slider("Risk threshold", 0.05, 0.95, 0.5, 0.05)
cost = st.sidebar.number_input("Outreach cost per customer ($)", min_value=0.0, value=15.0)
months = st.sidebar.number_input("Revenue horizon (months)", min_value=1, max_value=24, value=6)
tab1, tab2, tab3 = st.tabs(["Portfolio", "Customer explorer", "Model performance"])
with tab1:
    st.subheader("Sample portfolio")
    scored = examples.copy()
    scored["Churn probability"] = predict(model, examples)
    scored["Revenue at risk ($)"] = scored["Churn probability"] * scored["MonthlyCharges"] * months
    flagged = scored[scored["Churn probability"] >= threshold]
    a,b,c,d = st.columns(4)
    a.metric("Sample customers", len(scored))
    b.metric("Flagged customers", len(flagged))
    c.metric("Expected revenue at risk", f"${scored['Revenue at risk ($)'].sum():,.0f}")
    d.metric("Flagged outreach cost", f"${len(flagged)*cost:,.0f}")
    left,right = st.columns(2)
    left.plotly_chart(px.histogram(scored, x="Churn probability", nbins=20, title="Risk distribution"), use_container_width=True)
    right.plotly_chart(px.bar(scored.groupby("Contract", as_index=False)["Churn probability"].mean(), x="Contract", y="Churn probability", title="Mean risk by contract"), use_container_width=True)
    st.dataframe(scored.sort_values("Churn probability", ascending=False), use_container_width=True)
    st.caption("Revenue at risk = predicted probability × monthly charges × horizon. This is a scenario estimate, with no assumed intervention effectiveness.")
with tab2:
    idx = st.selectbox("Choose a sample profile", range(len(examples)))
    record = examples.iloc[idx].to_dict()
    with st.form("profile"):
        cols = st.columns(3)
        for i, key in enumerate(FEATURES):
            with cols[i % 3]:
                if key in NUMERIC:
                    record[key] = st.number_input(key, min_value=0.0, max_value=120.0 if key == "tenure" else None, value=float(record[key]))
                else:
                    opts = CATEGORIES[key]
                    record[key] = st.selectbox(key, opts, index=opts.index(record[key]) if record[key] in opts else 0)
        st.form_submit_button("Calculate risk")
    frame = pd.DataFrame([record])
    p = float(predict(model, frame)[0])
    st.metric("Predicted churn probability", f"{p:.1%}", "Flag for outreach" if p >= threshold else "Below threshold")
    values = explain(model, frame)[0]
    factors = pd.DataFrame({"Feature": FEATURES, "SHAP contribution": values})
    factors = factors.reindex(factors["SHAP contribution"].abs().sort_values(ascending=False).index).head(8)
    st.plotly_chart(px.bar(factors, x="SHAP contribution", y="Feature", orientation="h", title="Largest contributions to log-odds"), use_container_width=True)
    st.write("Suggested outreach")
    for action in recommendations(record):
        st.write("- " + action)
    st.caption("Suggestions are rules for human review. SHAP values describe model associations.")
with tab3:
    st.subheader("Held-out test results")
    st.dataframe(pd.DataFrame({"CatBoost": report["catboost_test"], "Logistic regression": report["logistic_test"]}), use_container_width=True)
    st.write(f"Test customers: {report['test_rows']:,}. Classification threshold for metrics: 0.5.")
    st.write(report["split"])
    st.caption("Random stratified split on a historical sample. Results do not establish future performance or retention uplift.")

