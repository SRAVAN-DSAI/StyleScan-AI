import streamlit as st
import requests
import base64
from io import BytesIO

# Backend Connection
API_URL = "http://backend:8000"

# Page Configuration
st.set_page_config(
    page_title="StyleScan AI", 
    layout="wide"
)

# Custom CSS for Professional Styling
st.markdown("""
<style>
    div[data-testid="stImage"] img { border-radius: 4px; }
    .stMetric { background-color: #f0f2f6; padding: 10px; border-radius: 5px; }
    /* Dark mode support */
    @media (prefers-color-scheme: dark) {
        .stMetric { background-color: #262730; }
    }
</style>
""", unsafe_allow_html=True)

st.title("StyleScan AI: Market Valuation Engine")
st.markdown("---")

# --- Sidebar: Controls & System Health ---
with st.sidebar:
    st.header("System Status")
    
    # Poll Backend Metrics
    try:
        res = requests.get(f"{API_URL}/metrics", timeout=2)
        if res.status_code == 200:
            m = res.json()
            if "error" not in m:
                st.subheader("Model Performance")
                c1, c2 = st.columns(2)
                c1.metric("R2 Score", f"{m.get('R2_Score', 0)}")
                c2.metric("MAE", f"₹{m.get('MAE', 0)}")
                st.success("Services Online")
            else:
                st.warning("Metrics Pending")
        else:
            st.warning("Metrics Unavailable")
    except:
        st.error("Backend Disconnected")

    st.markdown("---")
    st.header("Input")
    uploaded_file = st.file_uploader("Upload Product Image", type=["jpg", "png", "jpeg"])
    
    if uploaded_file:
        st.image(uploaded_file, caption="Analysis Target", use_container_width=True)
        
        if st.button("Generate Valuation", type="primary"):
            with st.spinner("Processing Market Data..."):
                try:
                    files = {"file": uploaded_file.getvalue()}
                    response = requests.post(f"{API_URL}/analyze", files=files)
                    
                    if response.status_code == 200:
                        st.session_state['result'] = response.json()
                        st.session_state['messages'] = []
                    else:
                        st.error(f"Analysis Failed: {response.text}")
                except Exception as e:
                    st.error(f"Network Error: {e}")

# --- Main Dashboard ---
if 'result' in st.session_state:
    data = st.session_state['result']
    
    # 1. Primary Valuation Metrics
    st.subheader("Valuation Summary")
    m1, m2, m3, m4 = st.columns(4)
    
    m1.metric("Predicted Price", f"₹{data['predicted_price']:,.2f}")
    m2.metric("Confidence Score", f"{data['confidence_score'] * 100:.1f}%")
    m3.metric("Processing Latency", f"{data['latency_ms']} ms")
    m4.metric("Currency", "INR")

    # 2. Live Market Intelligence
    if data.get('live_market_data'):
        live = data['live_market_data']
        st.markdown("---")
        st.subheader("External Market Data (Real-Time)")
        
        l1, l2 = st.columns([1, 2])
        with l1:
            if live['avg_price']:
                st.metric("Market Average", f"₹{live['avg_price']:,.2f}", delta="Comparables")
            else:
                st.info("No external pricing data available.")
        
        with l2:
            st.markdown(f"**Insight:** {live['summary']}")
            if live['sources']:
                with st.expander("Source References"):
                    for s in live['sources']:
                        st.markdown(s)

    # 3. AI Analyst Report
    st.markdown("---")
    st.subheader("Analyst Assessment")
    st.info(data['ai_analysis'])

    # 4. Comparative Analysis Grid
    st.markdown("---")
    st.subheader("Internal Database Comparables")
    cols = st.columns(5)
    
    for idx, item in enumerate(data['evidence']):
        with cols[idx]:
            st.markdown(f"**Item #{idx+1}**")
            
            if item.get('image_data'):
                try:
                    img_bytes = base64.b64decode(item['image_data'])
                    st.image(BytesIO(img_bytes), use_container_width=True)
                except:
                    st.markdown("*(Image Unavailable)*")
            else:
                st.markdown("*(No Image)*")
            
            st.markdown(f"**₹{item['price']:,.0f}**")
            st.caption(f"{item['name'][:35]}...")
            st.caption(f"Brand: {item.get('brand', 'Unknown')}")

    # 5. Interactive Query Interface
    st.markdown("---")
    st.subheader("Market Intelligence Chat")
    
    if "messages" not in st.session_state: 
        st.session_state.messages = []
    
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Query pricing factors, brand positioning, or trends..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Analyzing..."):
                try:
                    payload = {
                        "user_query": prompt,
                        "history": st.session_state.messages[:-1],
                        "context_summary": data['ai_analysis'],
                        "evidence": data['evidence']
                    }
                    res = requests.post(f"{API_URL}/chat", json=payload)
                    
                    if res.status_code == 200:
                        reply = res.json()['reply']
                        st.markdown(reply)
                        st.session_state.messages.append({"role": "assistant", "content": reply})
                    else:
                        st.error("Service Unreachable")
                except Exception as e:
                    st.error(f"Error: {e}")

else:
    st.info("Upload an image to initiate market valuation.")
