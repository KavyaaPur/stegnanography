import streamlit as st
import cv2
import numpy as np
import pickle
import os
import base64
from PIL import Image
from io import BytesIO
import plotly.graph_objects as go
from ai_model.mini_srm import extract_srm_features

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Labyrinth- Stega", page_icon="🛡️", layout="wide", initial_sidebar_state="collapsed")

# --- CUSTOM CSS ---
st.markdown("""
    <style>
    .main {background-color: #0E1117;}
    h1, h2, h3 {color: #00FFCC;}
    .stAlert {background-color: #1E1E1E; border: 1px solid #333;}
    </style>
    """, unsafe_allow_html=True)

# --- LOAD THE CHAMPION BRAIN ---
@st.cache_resource
def load_model():
    model_path = "ai_model/saved_models/stego_rf_model.pkl"
    if os.path.exists(model_path):
        with open(model_path, "rb") as f:
            return pickle.load(f)
    return None

model = load_model()

# --- CRYPTOGRAPHIC HELPER FUNCTIONS ---
DELIMITER = "#####ZEN#####"

def hide_text(img_array, text):
    text += DELIMITER
    binary_msg = ''.join(format(ord(c), '08b') for c in text)
    flat_img = img_array.flatten()
    if len(binary_msg) > len(flat_img): return None
    for i in range(len(binary_msg)):
        flat_img[i] = (flat_img[i] & 254) | int(binary_msg[i])
    return flat_img.reshape(img_array.shape)

def extract_text(img_array):
    flat_img = img_array.flatten()
    lsbs = flat_img & 1
    valid_len = (len(lsbs) // 8) * 8
    bytes_array = np.packbits(lsbs[:valid_len])
    decoded_text = bytes_array.tobytes().decode('utf-8', errors='ignore')
    
    delimiter_idx = decoded_text.find(DELIMITER)
    if delimiter_idx != -1:
        return decoded_text[:delimiter_idx]
                
    return "🔒 FOREIGN PAYLOAD LOCKED.\n\nError: Protocol Mismatch or Missing Cryptographic Key.\n\nThe AI Engine successfully detected structural manipulation. However, the payload is encoded using an unknown algorithm. Decryption requires the attacker's original private key."

def calculate_local_entropy_map(gray_img, window_size=5):
    h, w = gray_img.shape
    sobelx = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)
    abs_sobel64f = np.sqrt(sobelx**2 + sobely**2)
    normalized_map = (abs_sobel64f / abs_sobel64f.max()) * 100
    return normalized_map

def get_visual_scars(img_array):
    if len(img_array.shape) == 3: 
        b_lsb = img_array[:, :, 0] & 1
        g_lsb = img_array[:, :, 1] & 1
        r_lsb = img_array[:, :, 2] & 1
        combined_lsb = b_lsb | g_lsb | r_lsb
        lsb_map = combined_lsb * 255
    else: 
        lsb_map = (img_array & 1) * 255
    return lsb_map.astype(np.uint8)

# --- GRAPH GENERATORS ---
def create_gauge_chart(probability):
    fig = go.Figure(go.Indicator(
        mode = "gauge+number", value = probability,
        number = {'suffix': "%", 'font': {'color': "white"}},
        title = {'text': "AI Threat Confidence", 'font': {'color': "white"}},
        gauge = {
            'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "white"},
            'bar': {'color': "rgba(0,0,0,0)"},
            'bgcolor': "black", 'borderwidth': 2, 'bordercolor': "gray",
            'steps': [
                {'range': [0, 40], 'color': "rgba(0, 255, 0, 0.3)"},
                {'range': [40, 75], 'color': "rgba(255, 165, 0, 0.4)"},
                {'range': [75, 100], 'color': "rgba(255, 0, 0, 0.5)"}],
            'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': probability}
        }
    ))
    fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)", font={'color': "white"})
    return fig

def create_markov_graph(features, title_text="Markov Vector Profile"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=features[:81], mode='lines', fill='tozeroy', name='Markov Vector', line=dict(color='#00FFCC', width=2)))
    fig.update_layout(title=title_text, height=250, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0.1)", xaxis=dict(showgrid=False, color="white"), yaxis=dict(showgrid=True, gridcolor="#333", color="white"))
    return fig

def create_localization_heatmap(gray_img, anomaly_map, max_dim=800):
    h, w = gray_img.shape
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        gray_img_small = cv2.resize(gray_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        anomaly_map_small = cv2.resize(anomaly_map, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        gray_img_small, anomaly_map_small = gray_img, anomaly_map
        new_h, new_w = h, w

    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=gray_img_small, colorscale='Greys', showscale=False, hoverinfo='skip', opacity=0.3))
    
    fig.add_trace(go.Heatmap(
        z=anomaly_map_small, colorscale='Reds', showscale=True, name='Anomaly Probability', 
        colorbar=dict(title=dict(text="Infection %", font=dict(color="white")), tickfont=dict(color="white"))
    ))
    
    fig.update_layout(title="Coordinate Anomaly Localization Map", height=450, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)", xaxis=dict(showgrid=False, color="white", range=[0, new_w], title="X Coordinate"), yaxis=dict(showgrid=False, color="white", range=[new_h, 0], title="Y Coordinate"))
    return fig

# --- UI HEADER ---
st.markdown("""
    <div style="text-align: center; padding: 1.5rem 0rem 2.5rem 0rem;">
        <h1 style="font-size: 3.5rem; font-weight: 800; margin-bottom: 0.5rem; letter-spacing: -1px; background: -webkit-linear-gradient(45deg, #00FFCC, #2b6cb0); -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
            Labyrinth- Stega
        </h1>
        <p style="font-size: 1.1rem; color: #A0AEC0; max-width: 800px; margin: 0 auto;">
            Exposing Covert Threats in Plain Sight.
        </p>
    </div>
""", unsafe_allow_html=True)
st.divider()

tab1, tab2 = st.tabs(["🔍 SOC Dashboard (Detect)", "💉 Red Team (Inject)"])

# ==========================================
# TAB 2: THE HACKER CONSOLE (INJECTOR)
# ==========================================
with tab2:
    st.subheader("Weaponize Target Payload")
    col_h1, col_h2 = st.columns([1.5, 2])
    
    with col_h1:
        inject_upload = st.file_uploader("Select Clean Cover Image", type=["png", "jpg", "jpeg"])
        if inject_upload:
            temp_path_clean = "temp_clean.png"
            with open(temp_path_clean, "wb") as f: f.write(inject_upload.getbuffer())
            st.image(inject_upload, use_container_width=True)
            with st.spinner("Extracting Clean Baseline Fingerprint..."):
                clean_features = extract_srm_features(temp_path_clean)
                if os.path.exists(temp_path_clean): os.remove(temp_path_clean)
            
    with col_h2:
        if inject_upload:
            st.markdown("### Initial Telemetry Scan")
            if clean_features is not None:
                st.plotly_chart(create_markov_graph(clean_features, "Baseline Markov Vector Profile (Pre-Infection)"), use_container_width=True)
            
            st.divider()
            
            payload_type = st.radio("Select Payload Type:", ["Text Message", "File Injection (Advanced)"], horizontal=True)
            
            secret_message = ""
            if payload_type == "Text Message":
                secret_message = st.text_area("Payload Text:", placeholder="Enter secret message...")
            else:
                st.info("⚠️ Keep files under 50KB to prevent pixel overflow (e.g., small PDFs, scripts, zip files).")
                uploaded_payload = st.file_uploader("Upload Malicious Payload File", type=["txt", "pdf", "zip", "mp3", "exe", "py", "csv"])
                if uploaded_payload:
                    file_bytes = uploaded_payload.read()
                    b64_encoded = base64.b64encode(file_bytes).decode('utf-8')
                    secret_message = f"ZEN_FILE:{uploaded_payload.name}::::{b64_encoded}"
            
            if st.button("☣️ COMPILE MALWARE", use_container_width=True):
                if not secret_message: st.warning("Payload empty.")
                else:
                    with st.spinner("Injecting payload into pixel grid. This may take a moment for files..."):
                        file_bytes = np.asarray(bytearray(inject_upload.read()), dtype=np.uint8)
                        cv_img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                        infected_img = hide_text(cv_img, secret_message)
                        
                        if infected_img is not None:
                            st.success("Weaponization Complete. Image structural baseline corrupted.")
                            is_success, buffer = cv2.imencode(".png", infected_img)
                            st.download_button("⬇️ Download Malware (.png)", data=BytesIO(buffer), file_name="infected_target.png", mime="image/png", type="primary", use_container_width=True)
                        else:
                            st.error("🚨 OVERFLOW ERROR: The file is too large for this image resolution. Please use a smaller file or a higher resolution image.")

# ==========================================
# TAB 1: THE SECURITY CONSOLE (DETECTOR)
# ==========================================
with tab1:
    col_s1, col_s2 = st.columns([1.2, 2.5])

    with col_s1:
        st.subheader("Target Acquisition")
        scan_upload = st.file_uploader("Upload Target Image", type=["png", "jpg", "jpeg"])
        if scan_upload is not None:
            image = Image.open(scan_upload)
            st.image(image, caption="Signal Locked", use_container_width=True)
            temp_path = "temp_scan.png"
            with open(temp_path, "wb") as f: f.write(scan_upload.getbuffer())

    with col_s2:
        st.subheader("Forensic Analysis Console")
        
        if scan_upload is None:
            st.info("Awaiting telemetry data...")
        else:
            if st.button("🚀 INITIATE OMNI-DIRECTIONAL SCAN", use_container_width=True):
                if model is None: st.error("Model missing.")
                else:
                    with st.spinner("Compiling Markov transition vectors and extracting payloads..."):
                        features = extract_srm_features(temp_path)
                        
                        if features is not None:
                            features_reshaped = features.reshape(1, -1)
                            prediction = model.predict(features_reshaped)[0]
                            probabilities = model.predict_proba(features_reshaped)[0]
                            infected_prob = probabilities[1] * 100
                            target_cv_img = cv2.imread(temp_path, cv2.IMREAD_COLOR)
                            target_gray_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
                            
                            dash_col1, dash_col2 = st.columns([1, 1.5])
                            with dash_col1:
                                if prediction == 1: st.error("🚨 CRITICAL THREAT DETECTED")
                                else: st.success("✅ SYSTEM SECURE")
                                st.plotly_chart(create_gauge_chart(infected_prob), use_container_width=True)
                            with dash_col2:
                                st.plotly_chart(create_markov_graph(features), use_container_width=True)
                            
                            st.divider()
                            st.subheader("⚠️ Payload Localization (Coordinate Mapping Graph)")
                            with st.spinner("Calculating local statistical anomaly map..."):
                                anomaly_map = calculate_local_entropy_map(target_gray_img)
                                st.plotly_chart(create_localization_heatmap(target_gray_img, anomaly_map), use_container_width=True)
                            st.caption("Red hot spots indicate high probability of local pixel manipulation.")

                            st.divider()
                            st.subheader("🔓 Decryption & Extraction Engine")
                            if prediction == 1:
                                decrypted_data = extract_text(target_cv_img)
                                
                                if decrypted_data.startswith("ZEN_FILE:"):
                                    if "::::" in decrypted_data:
                                        try:
                                            header, base64_payload = decrypted_data.split("::::")
                                            filename = header.replace("ZEN_FILE:", "")
                                            recovered_bytes = base64.b64decode(base64_payload)
                                            
                                            st.warning(f"🗃️ MULTIMEDIA PAYLOAD DETECTED: A hidden file was extracted from the image grid.")
                                            st.code(f"Original Filename: {filename}\nFile Size: {len(recovered_bytes)} bytes", language="text")
                                            
                                            st.download_button(
                                                label=f"⬇️ Download Recovered Payload ({filename})",
                                                data=recovered_bytes,
                                                file_name=f"recovered_{filename}",
                                                mime="application/octet-stream",
                                                type="primary"
                                            )
                                        except Exception as e:
                                            st.error(f"Failed to decode the Base64 file data. Error: {e}")
                                    else:
                                        st.error("🔒 Legacy Payload Detected: This image was infected using an older, locked protocol. Please inject a fresh payload using the current engine.")
                                else:
                                    st.code(decrypted_data, language="text")
                            else:
                                st.code("No linear cryptographic signature found.", language="text")
                            
                            st.divider()
                            with st.expander("👁️ Show Raw Layer 0 Bit Map (Click to Expand)"):
                                scar_image = get_visual_scars(target_cv_img)
                                st.image(scar_image, caption="Omni-Color 0th Bit Layer Map", use_container_width=True, clamp=True)
                                
                if os.path.exists(temp_path): os.remove(temp_path)