import streamlit as st
import requests
import speech_recognition as sr
import pyttsx3
import tempfile
import os
import base64
from datetime import datetime
from audio_recorder_streamlit import audio_recorder

# ==========================================
# PAGE CONFIG
# ==========================================
st.set_page_config(
    page_title="AI Medical Chatbot",
    page_icon="🩺",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================
st.markdown("""
<style>
.main {
    padding-top: 1rem;
}
.block-container {
    padding-top: 1rem;
    max-width: 1100px;
}
.title-box {
    background: linear-gradient(90deg, #0f172a, #1e293b);
    padding: 18px;
    border-radius: 16px;
    color: white;
    margin-bottom: 15px;
}
.user-msg {
    background-color: #e0f2fe;
    padding: 14px;
    border-radius: 14px;
    margin-bottom: 12px;
    border-left: 5px solid #0284c7;
    color: #0f172a;
}
.bot-msg {
    background-color: #f8fafc;
    padding: 14px;
    border-radius: 14px;
    margin-bottom: 18px;
    border-left: 5px solid #16a34a;
    color: #111827;
    white-space: pre-wrap;
}
.emergency-box {
    background-color: #fee2e2;
    color: #991b1b;
    padding: 14px;
    border-radius: 12px;
    border: 1px solid #fecaca;
    font-weight: 600;
    margin: 12px 0;
}
.disclaimer-box {
    background-color: #fff7ed;
    color: #9a3412;
    padding: 14px;
    border-radius: 12px;
    border: 1px solid #fdba74;
    margin-top: 16px;
}
.small-note {
    color: #475569;
    font-size: 13px;
}
.image-box {
    background-color: #f8fafc;
    padding: 14px;
    border-radius: 14px;
    border-left: 5px solid #7c3aed;
    margin-top: 12px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# TITLE
# ==========================================
st.markdown("""
<div class="title-box">
    <h1 style="margin:0;">🩺 AI Medical Chatbot</h1>
    <p style="margin:6px 0 0 0;">
        Offline healthcare assistant with text, voice, and medical image understanding.
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# SESSION STATE
# ==========================================
if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_answer" not in st.session_state:
    st.session_state.last_answer = ""

if "last_image_answer" not in st.session_state:
    st.session_state.last_image_answer = ""

# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("⚙️ Settings")

chat_model_name = st.sidebar.selectbox(
    "Choose Chat Model",
    ["phi3"],
    index=0
)

vision_model_name = st.sidebar.selectbox(
    "Choose Vision Model",
    ["llava"],
    index=0
)

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.3, 0.1)
max_tokens = st.sidebar.slider("Max Tokens", 100, 500, 250, 50)

voice_enabled = st.sidebar.checkbox("🔊 Enable Voice Output", value=True)

if st.sidebar.button("🗑️ Clear Chat History"):
    st.session_state.messages = []
    st.session_state.last_answer = ""
    st.session_state.last_image_answer = ""
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown("### ℹ️ Ollama Setup")
st.sidebar.write("Make sure Ollama is installed and required models are pulled locally.")
st.sidebar.code("ollama pull phi3", language="bash")
st.sidebar.code("ollama pull llava", language="bash")

# ==========================================
# EMERGENCY KEYWORDS
# ==========================================
EMERGENCY_KEYWORDS = [
    "chest pain",
    "difficulty breathing",
    "shortness of breath",
    "can't breathe",
    "not breathing",
    "severe bleeding",
    "fainted",
    "unconscious",
    "seizure",
    "stroke",
    "heart attack",
    "suicidal",
    "severe allergic reaction",
    "anaphylaxis",
    "blue lips",
    "severe head injury"
]

def is_emergency(text: str) -> bool:
    text = text.lower()
    return any(keyword in text for keyword in EMERGENCY_KEYWORDS)

# ==========================================
# TEXT TO SPEECH
# ==========================================
def speak_text(text):
    try:
        engine = pyttsx3.init()
        engine.setProperty("rate", 165)
        engine.setProperty("volume", 1.0)
        engine.say(text)
        engine.runAndWait()
        engine.stop()
    except Exception as e:
        st.warning(f"Voice output failed: {e}")

# ==========================================
# SPEECH TO TEXT
# ==========================================
def transcribe_audio_file(audio_bytes):
    recognizer = sr.Recognizer()

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
            temp_audio.write(audio_bytes)
            temp_audio_path = temp_audio.name

        with sr.AudioFile(temp_audio_path) as source:
            audio_data = recognizer.record(source)

        text = recognizer.recognize_google(audio_data)

        os.remove(temp_audio_path)
        return text

    except sr.UnknownValueError:
        return "Sorry, I could not understand the audio."
    except sr.RequestError:
        return "Speech recognition service is unavailable."
    except Exception as e:
        return f"Audio transcription failed: {e}"

# ==========================================
# OLLAMA CHAT RESPONSE
# ==========================================
def get_ollama_response(user_query, model="phi3", temp=0.3, max_tok=250):
    system_prompt = f"""
You are an AI medical assistant for educational purposes only.

Rules:
- Give general health information only.
- Suggest possible causes, not a confirmed diagnosis.
- Give basic self-care advice.
- Tell the user when to seek medical help.
- Keep the answer short, clear, and structured.
- Always include a disclaimer.
- Never claim certainty.

Response format:
1. Possible causes
2. What you can do now
3. When to seek medical care
4. Disclaimer

User query:
{user_query}
"""

    payload = {
        "model": model,
        "prompt": system_prompt,
        "stream": False,
        "options": {
            "temperature": temp,
            "num_predict": max_tok
        }
    }

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json=payload,
            timeout=300
        )

        if response.status_code == 200:
            data = response.json()
            return data.get("response", "No response generated.")

        elif response.status_code == 404:
            return f"❌ Model '{model}' not found. Run: ollama pull {model}"

        else:
            return f"❌ Ollama error {response.status_code}: {response.text}"

    except requests.exceptions.Timeout:
        return (
            "❌ Ollama took too long to respond.\n\n"
            "Fix:\n"
            "1. Use a smaller model like phi3\n"
            "2. Run `ollama pull phi3`\n"
            "3. Restart Streamlit"
        )

    except requests.exceptions.ConnectionError:
        return (
            "❌ Could not connect to Ollama.\n"
            "Make sure Ollama is running with:\n"
            "ollama serve"
        )

    except Exception as e:
        return f"❌ Error: {e}"

# ==========================================
# IMAGE -> BASE64
# ==========================================
def image_to_base64(uploaded_file):
    try:
        return base64.b64encode(uploaded_file.read()).decode("utf-8")
    except Exception as e:
        return None

# ==========================================
# OLLAMA IMAGE UNDERSTANDING
# ==========================================
def analyze_medical_image(uploaded_file, model="llava"):
    image_b64 = image_to_base64(uploaded_file)

    if not image_b64:
        return "❌ Failed to read the uploaded image."

    prompt = """
You are an AI medical image assistant for educational use only.

The user may upload:
- a skin rash / skin irritation image
- a prescription photo
- a medical report / lab report image

Your job:
- describe what the image appears to show
- provide general educational interpretation only
- suggest possible explanations, not diagnosis
- mention if the image is unclear
- recommend consulting a doctor / dermatologist / pharmacist / clinician where appropriate
- do NOT diagnose
- do NOT claim certainty
- do NOT prescribe treatment as a doctor

If the image is a skin-related image, use this structure:
1. What the image appears to show
2. Possible general explanations
3. Basic care / precautions
4. When to consult a dermatologist
5. Disclaimer

If the image is a prescription, use this structure:
1. What type of document/image it appears to be
2. Medicines / names you can identify (if readable)
3. Important note that medicine use must follow a licensed doctor/pharmacist
4. If text is unclear, say so
5. Disclaimer

If the image is a medical report, use this structure:
1. What kind of report it appears to be
2. Key readable values / observations (only if clearly visible)
3. General meaning in simple language
4. Ask the user to verify with a clinician
5. Disclaimer

Important:
- If text is unreadable, clearly say that image quality limits interpretation.
- Never say "you have X disease".
- Keep the answer simple and safe.
"""

    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_b64],
        "stream": False
    }

    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json=payload,
            timeout=300
        )

        if response.status_code == 200:
            data = response.json()
            return data.get("response", "No image response generated.")

        elif response.status_code == 404:
            return f"❌ Vision model '{model}' not found. Run: ollama pull {model}"

        else:
            return f"❌ Ollama image error {response.status_code}: {response.text}"

    except requests.exceptions.Timeout:
        return (
            "❌ Image analysis timed out.\n\n"
            "Possible fixes:\n"
            "- Use a smaller image\n"
            "- Make sure Ollama vision model is installed\n"
            "- Try again with llava"
        )

    except requests.exceptions.ConnectionError:
        return (
            "❌ Could not connect to Ollama.\n"
            "Run `ollama serve` and make sure Ollama is active."
        )

    except Exception as e:
        return f"❌ Error while analyzing image: {e}"

# ==========================================
# LAYOUT
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "💬 Chat",
    "🎤 Voice Assistant",
    "🖼️ Medical Image Understanding"
])

# ==========================================
# TAB 1: TEXT CHAT
# ==========================================
with tab1:
    st.subheader("Text-Based Healthcare Assistant")

    query = st.text_area(
        "Describe your symptoms or ask a health question:",
        placeholder="Example: I have fever, sore throat, and headache since yesterday...",
        height=150
    )

    col1, col2 = st.columns([1, 5])

    with col1:
        ask_btn = st.button("Get Advice")

    with col2:
        if query:
            st.caption(f"Characters: {len(query)}")

    if ask_btn:
        if not query.strip():
            st.warning("Please enter your symptoms or question.")
        else:
            if is_emergency(query):
                st.markdown("""
                <div class="emergency-box">
                🚨 This may describe an emergency. Please seek urgent medical help or contact emergency services immediately.
                </div>
                """, unsafe_allow_html=True)

            with st.spinner("Analyzing symptoms using offline AI..."):
                answer = get_ollama_response(
                    query,
                    model=chat_model_name,
                    temp=temperature,
                    max_tok=max_tokens
                )

                st.session_state.messages.append({
                    "user": query,
                    "assistant": answer,
                    "time": datetime.now().strftime("%H:%M"),
                    "type": "text"
                })
                st.session_state.last_answer = answer

                if voice_enabled:
                    speak_text(answer)

# ==========================================
# TAB 2: VOICE ASSISTANT
# ==========================================
with tab2:
    st.subheader("Voice-Based Healthcare Assistant")
    st.write("Record your question, convert speech to text, and get a spoken medical response.")

    st.markdown("### 🎙️ Record Your Voice")
    audio_bytes = audio_recorder(
        pause_threshold=2.0,
        sample_rate=41000
    )

    if audio_bytes:
        st.audio(audio_bytes, format="audio/wav")

        if st.button("Transcribe & Ask AI"):
            with st.spinner("Transcribing audio..."):
                transcribed_text = transcribe_audio_file(audio_bytes)

            st.markdown("### 📝 Transcribed Text")
            st.write(transcribed_text)

            if transcribed_text and "failed" not in transcribed_text.lower() and "sorry" not in transcribed_text.lower():
                if is_emergency(transcribed_text):
                    st.markdown("""
                    <div class="emergency-box">
                    🚨 This may describe an emergency. Please seek urgent medical help or contact emergency services immediately.
                    </div>
                    """, unsafe_allow_html=True)

                with st.spinner("Generating medical response..."):
                    answer = get_ollama_response(
                        transcribed_text,
                        model=chat_model_name,
                        temp=temperature,
                        max_tok=max_tokens
                    )

                st.markdown("### 🤖 Assistant Response")
                st.markdown(
                    f"<div class='bot-msg'>{answer}</div>",
                    unsafe_allow_html=True
                )

                st.session_state.messages.append({
                    "user": f"[Voice] {transcribed_text}",
                    "assistant": answer,
                    "time": datetime.now().strftime("%H:%M"),
                    "type": "voice"
                })
                st.session_state.last_answer = answer

                if voice_enabled:
                    speak_text(answer)

# ==========================================
# TAB 3: MEDICAL IMAGE UNDERSTANDING
# ==========================================
with tab3:
    st.subheader("Medical Image Understanding")
    st.write("Upload a skin image, prescription, or medical report for general educational interpretation.")

    image_type = st.selectbox(
        "Select image type",
        ["Skin / Rash Image", "Prescription Image", "Medical Report Image"]
    )

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

        if st.button("Analyze Medical Image"):
            with st.spinner("Analyzing medical image using Ollama vision model..."):
                image_answer = analyze_medical_image(
                    uploaded_file,
                    model=vision_model_name
                )

            st.markdown("### 🤖 Image Analysis Result")
            st.markdown(
                f"<div class='image-box'>{image_answer}</div>",
                unsafe_allow_html=True
            )

            st.session_state.messages.append({
                "user": f"[Image Upload] {image_type}",
                "assistant": image_answer,
                "time": datetime.now().strftime("%H:%M"),
                "type": "image"
            })

            st.session_state.last_image_answer = image_answer
            st.session_state.last_answer = image_answer

            if voice_enabled:
                speak_text(image_answer)

# ==========================================
# CHAT HISTORY
# ==========================================
st.markdown("---")
st.subheader("💬 Chat History")

if not st.session_state.messages:
    st.info("No conversation yet. Ask a question in text, use voice assistant, or upload a medical image.")
else:
    for chat in reversed(st.session_state.messages):
        st.markdown("### 👤 User")
        st.markdown(
            f"<div class='user-msg'>{chat['user']}<br><span class='small-note'>{chat['time']}</span></div>",
            unsafe_allow_html=True
        )

        st.markdown("### 🤖 Assistant")
        st.markdown(
            f"<div class='bot-msg'>{chat['assistant']}</div>",
            unsafe_allow_html=True
        )

# ==========================================
# SPEAK LAST ANSWER
# ==========================================
if st.session_state.last_answer:
    st.markdown("---")
    if st.button("🔊 Speak Last Answer Again"):
        speak_text(st.session_state.last_answer)

# ==========================================
# DISCLAIMER
# ==========================================
st.markdown("""
<div class="disclaimer-box">
⚠️ <b>Medical Disclaimer:</b> This chatbot provides general educational health information only.
It is not a substitute for professional medical advice, diagnosis, or treatment.
Image analysis is only a general interpretation and must not be treated as diagnosis.
If symptoms are severe, worsening, or urgent, consult a licensed healthcare professional or emergency service immediately.
</div>
""", unsafe_allow_html=True)