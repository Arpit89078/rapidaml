# app.py
import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import IsolationForest
import plotly.express as px
import plotly.graph_objects as go
from fpdf import FPDF
import io

st.set_page_config(page_title="RapidAML - Suspicious Transaction Detector", layout="wide")

# --------------------
# Helpers
# --------------------
def load_dataframe(uploaded):
    if uploaded.name.endswith(".csv"):
        df = pd.read_csv(uploaded, parse_dates=True, infer_datetime_format=True)
    else:
        df = pd.read_excel(uploaded, parse_dates=True, infer_datetime_format=True)
    # normalize column names
    df.columns = [c.strip() for c in df.columns]
    # require columns mapping - try common variations
    col_map = {}
    for c in df.columns:
        lc = c.lower()
        if "from" in lc and "acct" in lc: col_map[c] = "From_Account"
        elif "to" in lc and "acct" in lc: col_map[c] = "To_Account"
        elif "amount" == lc or "amt" in lc: col_map[c] = "Amount"
        elif "time" in lc or "timestamp" in lc or "date" in lc: col_map[c] = "Timestamp"
        elif "tx" in lc and "id" in lc: col_map[c] = "TransactionID"
    df = df.rename(columns=col_map)
    # basic required columns check
    required = ["From_Account","To_Account","Amount"]
    for r in required:
        if r not in df.columns:
            st.error(f"Uploaded file missing required column: {r}. Provide columns: From_Account, To_Account, Amount, Timestamp(optional).")
            st.stop()
    # ensure timestamp
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    else:
        df["Timestamp"] = pd.Timestamp.now()
    # coerce amount to numeric
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce").fillna(0)
    df = df.reset_index(drop=True)
    return df

def compute_features(df):
    df = df.copy()
    df['Amount_log'] = np.log1p(df['Amount'])
    sender_counts = df.groupby('From_Account').size().rename('sender_tx_count').to_dict()
    sender_sums = df.groupby('From_Account')['Amount'].sum().rename('sender_tx_sum').to_dict()
    receiver_counts = df.groupby('To_Account').size().rename('recv_tx_count').to_dict()
    df['sender_tx_count'] = df['From_Account'].map(sender_counts).fillna(0)
    df['sender_tx_sum'] = df['From_Account'].map(sender_sums).fillna(0)
    df['recv_tx_count'] = df['To_Account'].map(receiver_counts).fillna(0)
    df = df.sort_values("Timestamp").reset_index(drop=True)
    df['time_diff_prev'] = 9999999
    last_time = {}
    for i,row in df.iterrows():
        s = row['From_Account']
        if s in last_time:
            df.at[i,'time_diff_prev'] = (row['Timestamp'] - last_time[s]).total_seconds()
        last_time[s] = row['Timestamp']
    return df

def run_isolationforest(df, cont=0.02):
    feat_cols = ['Amount','Amount_log','sender_tx_count','sender_tx_sum','recv_tx_count','time_diff_prev']
    X = df[feat_cols].fillna(0).values
    clf = IsolationForest(n_estimators=200, contamination=cont, random_state=42)
    clf.fit(X)
    scores = clf.decision_function(X)  # higher -> normal
    norm = (scores.max() - scores) / (scores.max() - scores.min() + 1e-9)
    fraud_score = (norm * 100).round(1)
    return fraud_score, clf

def rule_based_reasons(df, score_threshold=60):
    reasons = []
    for _, r in df.iterrows():
        rs = []
        if r['Amount'] >= 200000: rs.append("Very high amount")
        if r['sender_tx_count'] >= 10 and r['sender_tx_sum'] > 100000: rs.append("High sender activity")
        if r['recv_tx_count'] >= 8: rs.append("Receiver receives many txns")
        if r['time_diff_prev'] < 60: rs.append("Rapid successive transactions")
        if r['From_Account'] == r['To_Account']: rs.append("Self-transfer")
        if r['Fraud_Score'] >= score_threshold: rs.append("Anomalous pattern detected by ML")
        if len(rs)==0: rs = ["No clear rule triggered"]
        reasons.append("; ".join(rs))
    return reasons

def generate_pdf_report(df_flagged, meta):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.cell(0, 10, txt="RapidAML - Suspicious Transaction Report", ln=1, align='C')
    pdf.ln(4)
    pdf.set_font("Arial", size=10)
    pdf.cell(0, 6, txt=f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", ln=1)
    pdf.cell(0,6, txt=f"Uploaded by: {meta.get('uploader','demo')}", ln=1)
    pdf.ln(4)
    pdf.set_font("Arial", size=11)
    pdf.cell(0,6, txt=f"Total flagged transactions: {len(df_flagged)}", ln=1)
    pdf.ln(4)
    pdf.set_font("Arial", size=9)
    th = pdf.font_size * 1.2
    headers = ["TxnID","From","To","Amount","FraudScore","Reason"]
    col_w = [30,30,30,30,25,45]
    for i,h in enumerate(headers):
        pdf.cell(col_w[i], th, h, border=1)
    pdf.ln(th)
    for i, r in df_flagged.head(30).iterrows():
        pdf.cell(col_w[0], th, str(r.get("TransactionID","-"))[:15], border=1)
        pdf.cell(col_w[1], th, str(r.get("From_Account",""))[:15], border=1)
        pdf.cell(col_w[2], th, str(r.get("To_Account",""))[:15], border=1)
        pdf.cell(col_w[3], th, f"{r.get('Amount',0):.2f}", border=1)
        pdf.cell(col_w[4], th, f"{r.get('Fraud_Score',0):.1f}", border=1)
        pdf.cell(col_w[5], th, str(r.get("Reason",""))[:40], border=1)
        pdf.ln(th)
    buf = io.BytesIO()
    pdf.output(buf)
    buf.seek(0)
    return buf

# --------------------
# UI
# --------------------
st.title("RapidAML — Real-time Suspicious Transaction Detector")
st.markdown("Upload transactions (CSV/XLSX). RapidAI flags suspicious transactions with a fraud score and explainable reasons. Download case report for LEA.")

uploaded = st.file_uploader("Upload CSV / Excel", type=["csv","xlsx"])
sample = st.checkbox("Use sample demo data instead (if no file)")

# --- NEW: Demo CSV Download Button ---
st.markdown("###  Demo Dataset")
st.write("If you don't have a file, download this demo CSV and upload it for testing.")
demo_csv = pd.DataFrame({
    "TransactionID":[f"D{i+1}" for i in range(20)],
    "From_Account":["ACC100","ACC101","ACC102","ACC103","ACC104"]*4,
    "To_Account":["ACC200","ACC201","ACC202","ACC203","ACC204"]*4,
    "Amount":[5000,250000,800,120000,45000]*4,
    "Timestamp": pd.date_range(end=pd.Timestamp.now(), periods=20, freq="H")
})
st.download_button("Download Demo CSV", demo_csv.to_csv(index=False).encode('utf-8'),
                   "demo_transactions.csv", "text/csv")

if not uploaded and not sample:
    st.info("Upload a transaction CSV (columns: From_Account, To_Account, Amount, Timestamp optional) or tick sample.")
    st.stop()

if sample and not uploaded:
    np.random.seed(1)
    n=500
    df = pd.DataFrame({
        "TransactionID":[f"T{i+1}" for i in range(n)],
        "From_Account":[f"ACC{np.random.randint(100,200)}" for _ in range(n)],
        "To_Account":[f"ACC{np.random.randint(200,320)}" for _ in range(n)],
        "Amount": np.random.randint(100,300000, n),
        "Timestamp": pd.date_range(end=pd.Timestamp.now(), periods=n, freq="H")
    })
else:
    df = load_dataframe(uploaded)

st.sidebar.header("Analysis Settings")
contamination = st.sidebar.slider("Expected fraction of anomalies (contamination)", 0.001, 0.1, 0.02, 0.001)
score_thr = st.sidebar.slider("Fraud score threshold (flag >= )", 10, 90, 60, 1)
min_amount_filter = st.sidebar.number_input("Min Amount filter (show tx >= )", min_value=0, value=0)

with st.spinner("Computing features and anomaly scores..."):
    df = compute_features(df)
    fraud_score, clf = run_isolationforest(df, cont=contamination)
    df['Fraud_Score'] = fraud_score
    df['Reason'] = rule_based_reasons(df, score_threshold=score_thr)
    df['Flag'] = np.where(df['Fraud_Score'] >= score_thr, "Suspicious", "Normal")
    df_display = df[df['Amount'] >= min_amount_filter].copy()

col1, col2, col3 = st.columns(3)
col1.metric("Total Transactions", len(df))
col2.metric("Total Suspicious", int((df['Flag']=="Suspicious").sum()))
col3.metric("Max Fraud Score", float(df['Fraud_Score'].max()))

st.subheader("Interactive Investigator View")
c1, c2, c3 = st.columns([2,2,1])
sel_account = c1.selectbox("Filter by From_Account (All)", options=["All"] + sorted(df['From_Account'].unique().tolist()))
sel_to = c2.selectbox("Filter by To_Account (All)", options=["All"] + sorted(df['To_Account'].unique().tolist()))
if sel_account != "All":
    df_display = df_display[df_display['From_Account']==sel_account]
if sel_to != "All":
    df_display = df_display[df_display['To_Account']==sel_to]

st.dataframe(df_display.sort_values("Fraud_Score", ascending=False).reset_index(drop=True).loc[:, 
    ["TransactionID","From_Account","To_Account","Amount","Timestamp","Fraud_Score","Flag","Reason"]].head(200),
    use_container_width=True)

st.subheader("Visualizations")
fig1 = px.histogram(df, x="Fraud_Score", nbins=30, title="Fraud Score Distribution", color=df['Flag'])
st.plotly_chart(fig1, use_container_width=True)

fig2 = px.line(df.sort_values("Timestamp"), x="Timestamp", y="Amount", title="Transaction Amounts Over Time")
st.plotly_chart(fig2, use_container_width=True)

top_recv = df[df['Flag']=="Suspicious"]['To_Account'].value_counts().reset_index().rename(columns={"index":"To_Account","To_Account":"count"}).head(10)
if not top_recv.empty:
    fig3 = px.bar(top_recv, x="To_Account", y="count", title="Top Receivers among Suspicious Transactions")
    st.plotly_chart(fig3, use_container_width=True)

st.subheader("Export / Case Report")
flagged = df[df['Flag']=="Suspicious"].sort_values("Fraud_Score", ascending=False)
if not flagged.empty:
    st.download_button("Download flagged transactions (CSV)", flagged.to_csv(index=False).encode('utf-8'),
                       "flagged_transactions.csv", "text/csv")
    if st.button("Generate PDF Case Report (Top 30)"):
        pdf_buf = generate_pdf_report(flagged.head(30), meta={"uploader":"RapidAML Demo"})
        st.download_button("Download PDF Report", data=pdf_buf,
                           file_name="rapidaml_case_report.pdf", mime="application/pdf")
else:
    st.info("No suspicious transactions found with current threshold.")

st.markdown("### Notes & Next Steps")
st.write("- This demo uses unsupervised ML + rule-based logic for explainability.") 
st.write("- Production: integrate KYC/KYB features, account metadata, graph-cycle detection and bank APIs.")
