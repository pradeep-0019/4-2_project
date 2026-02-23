import requests
import streamlit as st
from datetime import datetime

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(
    page_title="Telecom Churn Predictor",
    page_icon="📶",
    layout="wide",
)

try:
    API_BASE = st.secrets.get("API_BASE", "http://localhost:8000")
except Exception:
    API_BASE = "http://localhost:8000"

# -----------------------------
# HELPERS
# -----------------------------
def api_get(path, params=None):
    url = f"{API_BASE}{path}"
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()

def api_post(path, payload):
    url = f"{API_BASE}{path}"
    r = requests.post(url, json=payload, timeout=60)
    r.raise_for_status()
    return r.json()

def risk_badge(prob, thr):
    # simple bands for business-friendly display
    if prob >= max(thr, 0.80):
        return "🔴 HIGH RISK", "Customer is very likely to churn."
    elif prob >= thr:
        return "🟠 MEDIUM RISK", "Customer is above threshold; watch closely."
    elif prob >= max(thr - 0.15, 0.0):
        return "🟡 LOW RISK", "Customer is below threshold but not fully safe."
    else:
        return "🟢 VERY LOW RISK", "Customer is unlikely to churn."

def fmt_pct(x):
    return f"{x*100:.2f}%"

# -----------------------------
# UI - HEADER
# -----------------------------
st.markdown(
    """
    <div style="padding:14px 18px; border-radius:14px; background:#0E1117; border:1px solid #222;">
      <h2 style="margin:0;">📶 Telecom Churn Predictor</h2>
      <p style="margin:6px 0 0 0; color:#b7b7b7;">
        Pick a customer ID → we fetch their last 3-month usage pattern → predict churn risk.
      </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.write("")

# -----------------------------
# SIDEBAR - SETTINGS
# -----------------------------
with st.sidebar:
    st.subheader("⚙️ Settings")
    api_base_input = st.text_input("Flask API Base URL", value=API_BASE)
    if api_base_input != API_BASE:
        API_BASE = api_base_input

    st.caption("Tip: Keep Flask running on port 8000.")
    st.divider()

    st.subheader("📌 About")
    st.write(
        "- **Input:** Customer ID only (no manual 51 values)\n"
        "- **Model:** Region-wise sequence ensemble\n"
        "- **Output:** Probability + label using saved threshold"
    )

# -----------------------------
# MAIN - SELECTORS
# -----------------------------
col1, col2, col3, col4 = st.columns([1.0, 1.0, 2.2, 1.2], vertical_alignment="bottom")

# 1) Region
with col1:
    # If later you add more regions, add a /regions endpoint in Flask.
    region_id = st.text_input("Region ID", value="109")

# 2) Split
with col2:
    split = st.selectbox("Dataset Split", ["test", "val", "train"], index=0)

# 3) Customers list
with col3:
    customers = []
    err = None
    try:
        resp = api_get("/customers", params={"region_id": region_id, "split": split, "limit": 200})
        customers = resp.get("customers", [])
    except Exception as e:
        err = str(e)

    if err:
        st.error(f"Could not load customers from API. Error: {err}")
        customer_id = None
    else:
        customer_id = st.selectbox(
            "Customer ID (search + select)",
            options=customers,
            index=0 if customers else None
        )

# 4) Predict button
with col4:
    predict_clicked = st.button("🚀 Predict Churn", use_container_width=True)

st.write("")

# -----------------------------
# PREDICTION RESULT
# -----------------------------
if predict_clicked:
    if not customer_id:
        st.warning("Please select a valid customer.")
    else:
        with st.spinner("Predicting..."):
            try:
                # Customer-based endpoint (recommended)
                pred = api_post("/predict_by_customer", {
                    "region_id": region_id,
                    "customer_id": customer_id,
                    "split": split
                })
            except requests.exceptions.HTTPError as e:
                st.error(f"API Error: {e.response.text if e.response is not None else str(e)}")
                pred = None
            except Exception as e:
                st.error(f"Unexpected error: {e}")
                pred = None

        if pred and pred.get("status") == "ok":
            prob = float(pred["churn_probability"])
            thr  = float(pred["threshold"])
            label = int(pred["churn_label"])
            model_name = pred.get("model", "-")
            bundle = pred.get("bundle_type", "-")

            badge, msg = risk_badge(prob, thr)

            # Top KPIs
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Churn Probability", fmt_pct(prob))
            k2.metric("Decision Threshold", fmt_pct(thr))
            k3.metric("Predicted Label", "CHURN" if label == 1 else "NO CHURN")
            k4.metric("Model", model_name)

            st.markdown("---")

            # Big status card
            st.markdown(
                f"""
                <div style="padding:16px 18px; border-radius:16px; border:1px solid #222; background:#0E1117;">
                  <h3 style="margin:0;">{badge}</h3>
                  <p style="margin:6px 0 0 0; color:#b7b7b7;">{msg}</p>
                  <p style="margin:10px 0 0 0; color:#b7b7b7;">
                    <b>Customer:</b> {customer_id} &nbsp; | &nbsp;
                    <b>Region:</b> {region_id} &nbsp; | &nbsp;
                    <b>Split:</b> {split} &nbsp; | &nbsp;
                    <b>Bundle:</b> {bundle}
                  </p>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.write("")

            # Explanation section (simple, business-friendly)
            with st.expander("🧠 What does this mean?", expanded=True):
                st.write(
                    f"""
                    - The model looks at the **last 3 months** of the customer's usage pattern (sequence input).
                    - It outputs a churn probability (**{fmt_pct(prob)}**).
                    - We compare it with a tuned threshold (**{fmt_pct(thr)}**) to decide churn / no churn.
                    - If probability ≥ threshold → **CHURN** else **NO CHURN**.
                    """
                )

            # Debug section
            with st.expander("🔍 Technical details (optional)"):
                st.json({
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "api_base": API_BASE,
                    "raw_response": pred
                })

        else:
            st.error("Prediction failed. Check Flask logs.")
else:
    st.info("Select customer and click **Predict Churn**.")
