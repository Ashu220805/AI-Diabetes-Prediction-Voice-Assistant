# ==========================================================================='
# 🩺 AI DIABETES ASSISTANT — FULL WORKING app.py
# ✅ Prediction + History Charts + Voice Chatbot (Only)
# ✅ Fully cleaned, NO errors, NO broken triple quotes
# ==========================================================================='

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import streamlit as st

# ---------------- Optional imports ----------------
try:
    from sentence_transformers import SentenceTransformer, util
    import torch
    HAVE_EMBED = True
except Exception:
    HAVE_EMBED = False

try:
    import pyttsx3
    HAVE_TTS = True
except Exception:
    HAVE_TTS = False

# ---------------- UI Config ----------------
st.set_page_config(page_title="AI Diabetes Assistant", page_icon="🩺", layout="centered")

st.markdown(
    """
<style>
body { background: linear-gradient(135deg,#d9f7ff,#e4ffe7,#ffe6e6); }
.card { background: rgba(255,255,255,0.92); border-radius: 18px; padding: 20px; box-shadow: 0 8px 18px rgba(0,0,0,0.25); }
.stButton>button { background: linear-gradient(90deg,#0072ff,#00c6ff); color: white; border-radius: 12px; padding: 12px 20px; }
.stButton>button:hover { transform: scale(1.05); }
.advice { background: rgba(255,255,255,0.96); border-radius: 14px; padding: 16px; }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------- Paths ----------------
MODEL_PATH = "pipeline.pkl"
REF_PATH = "X_train_raw.csv"
KB_PATH = "health_knowledge.csv"

# ---------------- Load Model ----------------
if not os.path.exists(MODEL_PATH) or not os.path.exists(REF_PATH):
    st.error("❌ Missing pipeline.pkl or X_train_raw.csv.")
    st.stop()

pipeline = joblib.load(MODEL_PATH)
df_reference = pd.read_csv(REF_PATH)

# ---------------- BMI Category ----------------
def bmi_category(v: float) -> str:
    if v < 18.5:
        return "Underweight"
    elif v < 25:
        return "Normal"
    elif v < 30:
        return "Overweight"
    return "Obese"

# ---------------- Prediction Logic ----------------
def predict_single(pipeline, raw_tuple, df_reference):
    cols = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
    ]
    x = pd.DataFrame([raw_tuple], columns=cols)

    x["BMI_Category"] = x["BMI"].apply(bmi_category)
    age_bins = [0, 20, 30, 40, 50, 60, 70, 120]
    labels = ["<20", "20s", "30s", "40s", "50s", "60s", "70+"]
    x["Age_Group"] = pd.cut(x["Age"], bins=age_bins, labels=labels, include_lowest=True)

    x = pd.get_dummies(x, columns=["BMI_Category", "Age_Group"], drop_first=False)
    x = x.reindex(columns=df_reference.columns, fill_value=0)

    pred = pipeline.predict(x)[0]
    prob = pipeline.predict_proba(x)[0][1]

    return ("Diabetic" if pred == 1 else "Non-Diabetic"), float(prob)

# ---------------- Advice ----------------
def doctor_advice(label: str, prob: float) -> str:
    if label == "Diabetic":
        if prob > 0.8:
            return "🩸 High Risk — Immediate medical consultation advised."
        elif prob > 0.5:
            return "⚠️ Moderate Risk — Improve diet and exercise."
        else:
            return "🟡 Borderline — Monitor regularly."
    else:
        if prob < 0.3:
            return "✅ Excellent health — Keep going!"
        elif prob < 0.6:
            return "🙂 Low risk — Avoid junk food."
        return "⚠️ Slight risk — Monitor occasionally."

# ---------------- TTS ----------------
def speak_text(text: str) -> bool:
    if not HAVE_TTS:
        return False
    try:
        eng = pyttsx3.init()
        eng.setProperty("rate", 170)
        eng.say(text)
        eng.runAndWait()
        return True
    except Exception:
        return False

# ---------------- Chatbot Knowledge Base ----------------
kb_df, kb_embeddings = None, None

@st.cache_resource
def load_embedder():
    if HAVE_EMBED:
        try:
            return SentenceTransformer("all-MiniLM-L6-v2")
        except Exception:
            return None
    return None

embedder = load_embedder()

def load_kb():
    global kb_df, kb_embeddings
    if not os.path.exists(KB_PATH):
        return
    kb_df = pd.read_csv(KB_PATH).dropna()
    if embedder is not None:
        kb_embeddings = embedder.encode(kb_df["question"].tolist(), convert_to_tensor=True)

load_kb()

def ai_chat(q: str) -> str:
    if kb_df is None or kb_embeddings is None:
        return "General tip: Eat clean, hydrate, sleep well and walk daily."
    q_emb = embedder.encode(q, convert_to_tensor=True)
    sims = util.pytorch_cos_sim(q_emb, kb_embeddings)
    idx = int(torch.argmax(sims))
    return kb_df.iloc[idx]["answer"]

# ---------------- Session Data ----------------
if "history" not in st.session_state:
    st.session_state.history = []
if "voice_chat" not in st.session_state:
    st.session_state.voice_chat = []

# ---------------- Tabs ----------------
st.title("🩺 AI Diabetes Assistant — Voice Version")

tab_pred, tab_hist, tab_voice = st.tabs([
    "📊 Prediction",
    "📈 History & Charts",
    "🗣️ Voice Chatbot",
])

# ---------------- Prediction Tab ----------------
with tab_pred:
    st.markdown('<div class="card">', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        Preg = st.number_input("Pregnancies", 0, 20, 2)
        Gluc = st.number_input("Glucose", 0, 300, 120)
        BP = st.number_input("Blood Pressure", 0, 200, 70)
        ST = st.number_input("Skin Thickness", 0, 99, 20)
    with c2:
        Ins = st.number_input("Insulin", 0, 900, 79)
        BMI = st.number_input("BMI", 0.0, 70.0, 25.0)
        DPF = st.number_input("Pedigree Function", 0.0, 3.0, 0.351)
        Age = st.number_input("Age", 1, 120, 29)

    if st.button("Predict", use_container_width=True):
        vals = (Preg, Gluc, BP, ST, Ins, BMI, DPF, Age)
        label, prob = predict_single(pipeline, vals, df_reference)

        st.session_state.history.append(
            {
                "Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "Glucose": Gluc,
                "BMI": BMI,
                "Age": Age,
                "Probability": round(prob, 3),
                "Result": label,
            }
        )

        st.subheader(f"Result: {label}")
        st.write(f"Probability: `{prob:.3f}`")

        adv = doctor_advice(label, prob)
        st.markdown(f"<div class='advice'>{adv}</div>", unsafe_allow_html=True)

        if st.toggle("🔊 Voice Advice"):
            ok = speak_text(adv)
            if not ok:
                st.markdown(
                    f"""
                    <script>
                    let u = new SpeechSynthesisUtterance({adv!r});
                    u.rate = 1.05; u.pitch = 1.0; speechSynthesis.speak(u);
                    </script>
                    """,
                    unsafe_allow_html=True,
                )

    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- History & Charts ----------------
with tab_hist:
    if len(st.session_state.history) == 0:
        st.info("No history yet.")
    else:
        dfh = pd.DataFrame(st.session_state.history)
        st.dataframe(dfh, use_container_width=True)

        dfh_tail = dfh.tail(20).reset_index(drop=True)

        fig, ax = plt.subplots()
        ax.plot(dfh_tail["Glucose"], dfh_tail["Probability"], marker="o")
        ax.set_xlabel("Glucose")
        ax.set_ylabel("Probability")
        ax.set_title("Glucose vs Probability")
        st.pyplot(fig, clear_figure=True)

        fig2, ax2 = plt.subplots()
        ax2.plot(dfh_tail["BMI"], dfh_tail["Probability"], marker="s")
        ax2.set_xlabel("BMI")
        ax2.set_ylabel("Probability")
        ax2.set_title("BMI vs Probability")
        st.pyplot(fig2, clear_figure=True)

        # Extra combined comparison
        fig3, ax3 = plt.subplots()
        ax3.plot(range(len(dfh_tail)), dfh_tail["Glucose"], marker="o", label="Glucose")
        ax3.plot(range(len(dfh_tail)), dfh_tail["BMI"], marker="s", label="BMI")
        ax3.set_xlabel("Entry Index (Recent → Latest)")
        ax3.set_title("Glucose & BMI — Recent Comparison")
        ax3.legend()
        st.pyplot(fig3, clear_figure=True)

# ---------------- Voice Chatbot ----------------
with tab_voice:
    st.subheader("🗣️ Voice AI Doctor")

    # ✅ Voice Input + Browser TTS Script
    st.markdown(
        """
        <script>
        function startVoiceInput(){
            const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
            if(!SR){ alert('Speech Recognition not supported. Use Chrome or Edge.'); return; }
            let r = new SR();
            r.lang='en-US'; r.interimResults=false;
            r.onresult = function(e){
                let text = e.results[0][0].transcript;
                let box = document.getElementById('voice_box');
                if(box){ box.value=text; box.dispatchEvent(new Event('input',{bubbles:true})); }
            }
            r.onerror = function(e){ console.log('Speech Error:', e.error); }
            r.start();
        }
        function speakBrowserText(msg){
            let u = new SpeechSynthesisUtterance(msg);
            u.rate = 1.05; u.pitch = 1.0; window.speechSynthesis.speak(u);
        }
        </script>
        <button onclick="startVoiceInput()" style="background:#ff4b4b;color:white;padding:10px 16px;border:none;border-radius:8px;font-size:16px;cursor:pointer;margin-bottom:10px;">🎤 Speak to AI Doctor</button>
        """,
        unsafe_allow_html=True,
    )

    # ✅ Input field bound to JS
    user_voice_text = st.text_input("Say something...", key="voice_input")

    st.markdown(
        """
        <script>
        const vb = window.parent.document.querySelector('input[id^="voice_input"]');
        if (vb) vb.id = "voice_box";
        </script>
        """,
        unsafe_allow_html=True,
    )

    # ✅ Process message
    if st.button("Send", use_container_width=True):
        if user_voice_text.strip():
            reply = ai_chat(user_voice_text)
            st.session_state.voice_chat.append(("You", user_voice_text))
            st.session_state.voice_chat.append(("AI Doctor", reply))

            ok = speak_text(reply)
            if not ok:
                st.markdown(
                    f"""
                    <script>
                    speakBrowserText({reply!r});
                    </script>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.warning("Please say or type something.")

    # ✅ Chat History
    if st.session_state.voice_chat:
        st.markdown("### 💬 Conversation History")
        for sender, msg in st.session_state.voice_chat:
            if sender == "You":
                st.markdown(f"**🧑 You:** {msg}")
            else:
                st.markdown(f"**🤖 AI Doctor:** {msg}")
