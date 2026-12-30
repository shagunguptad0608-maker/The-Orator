import os
import time
import re
import json
import sqlite3
import hashlib
import wave
import numpy as np
import random
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt
from google import genai
from google.genai import types

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "The Orator.db"
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
def safe_generate(client, contents, config=None):
    models_to_try = [DEFAULT_MODEL, "gemini-3.5-flash-lite", "gemini-3.5-flash-lite"]
    last_error = None
    for attempt in range(3):
        for model_name in models_to_try:
            try:
                if config:
                    return client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                return client.models.generate_content(
                    model=model_name,
                    contents=contents,
                )
            except Exception as err:
                last_error = err
                if "503" in str(err) or "UNAVAILABLE" in str(err):
                    time.sleep(2)
                    continue
                raise err
    raise last_error

st.set_page_config(
    page_title="The Orator",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------- Persistence ----------------------------

def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                pin_hash TEXT NOT NULL,
                created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT DEFAULT 'guest',
                created_at TEXT NOT NULL,
                topic TEXT NOT NULL,
                stance TEXT NOT NULL,
                mode TEXT NOT NULL,
                score REAL NOT NULL,
                logic REAL,
                clarity REAL,
                evidence REAL,
                persuasion REAL,
                delivery REAL,
                transcript TEXT,
                feedback_json TEXT
            )
        """)
        cols = [r[1] for r in conn.execute("PRAGMA table_info(sessions)").fetchall()]
        if "username" not in cols:
            conn.execute("ALTER TABLE sessions ADD COLUMN username TEXT DEFAULT 'guest'")
        conn.commit()


def hash_pin(pin: str) -> str:
    return hashlib.sha256(pin.strip().encode()).hexdigest()


def register_user(username: str, pin: str):
    uname = username.strip().lower()
    if len(uname) < 3 or len(pin.strip()) < 4:
        return False, "Username must be at least 3 characters and PIN at least 4 digits."
    try:
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO users (username, pin_hash, created_at) VALUES (?, ?, ?)",
                (uname, hash_pin(pin), datetime.now().isoformat(timespec="seconds")),
            )
            conn.commit()
        return True, "Account created! You are now logged in."
    except sqlite3.IntegrityError:
        return False, "Username already taken! Choose a unique username or log in."


def verify_user(username: str, pin: str) -> bool:
    uname = username.strip().lower()
    with get_connection() as conn:
        row = conn.execute("SELECT pin_hash FROM users WHERE username = ?", (uname,)).fetchone()
    return bool(row and row[0] == hash_pin(pin))


def save_session(topic, stance, mode, data):
    uname = st.session_state.get("current_user") or "guest"
    rubric = data.get("argument_scores", {})
    delivery = data.get("delivery_score", 0)
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO sessions (
                username, created_at, topic, stance, mode, score, logic, clarity,
                evidence, persuasion, delivery, transcript, feedback_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uname,
                datetime.now().isoformat(timespec="seconds"),
                topic,
                stance,
                mode,
                float(data.get("overall_score", 0)),
                float(rubric.get("Logic", 0)),
                float(rubric.get("Clarity", 0)),
                float(rubric.get("Evidence", 0)),
                float(rubric.get("Persuasiveness", 0)),
                float(delivery),
                data.get("transcript", ""),
                json.dumps(data, ensure_ascii=False),
            ),
        )
        conn.commit()


def load_sessions(limit=200):
    uname = st.session_state.get("current_user") or "guest"
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM sessions WHERE username = ? ORDER BY id DESC LIMIT ?",
            (uname, limit),
        ).fetchall()
    return pd.DataFrame([dict(row) for row in rows])


initialize_database()
# ---------------------------- Session state ----------------------------

defaults = {
    "latest_data": None,
    "latest_topic": "",
    "latest_stance": "",
    "latest_mode": "",
    "chat_messages": [],
    "research_result": None,
    "selected_topic": "",
    "theme": "Dark",
    "model_name": DEFAULT_MODEL,
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

def analyze_wav_audio(audio_bytes):
    import io
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        rate = wf.getframerate()
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32)
        if wf.getnchannels() == 2:
            samples = samples[::2]
        duration = round(len(samples) / float(rate), 1)
        rms_energy = round(float(np.sqrt(np.mean(np.square(samples)))) / 100.0, 1)
        peak_proj = round(float(np.max(np.abs(samples))) / 100.0, 1)
        # Downsample to 120 points for a clean waveform chart
        step = max(1, len(samples) // 120)
        wave_points = (samples[::step][:120] / 1000.0).tolist()
        return duration, rms_energy, peak_proj, wave_points
    
# ---------------------------- Styling ----------------------------
def create_brief_pdf(topic_text, brief_text):  # <-- Replace make_brief_pdf with the exact name from Ctrl+F
    from fpdf import FPDF
    import os

    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    font_path = "FreeSans.ttf" if os.path.exists("FreeSans.ttf") else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    bold_path = "FreeSansBold.ttf" if os.path.exists("FreeSansBold.ttf") else "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

    if os.path.exists(font_path):
        pdf.add_font("UniFont", "", font_path)
        pdf.add_font("UniFont", "B", bold_path if os.path.exists(bold_path) else font_path)
        font_name = "UniFont"
    else:
        font_name = "Helvetica"

    pdf.set_font(font_name, "B", 16)
    pdf.cell(0, 10, "The Orator - AI Research Brief", new_x="LMARGIN", new_y="NEXT")

    pdf.set_font(font_name, "", 11)
    pdf.multi_cell(0, 8, f"Motion: {topic_text}")
    pdf.ln(4)

    clean_body = brief_text.replace("**", "").replace("###", "").replace("##", "")
    pdf.multi_cell(0, 7, clean_body)
    return bytes(pdf.output())

def apply_theme(theme):
    if theme == "Dark":
        bg = "#0B1120"
        panel = "#111827"
        text = "#F1F5F9"
        muted = "#94A3B8"
        border = "#1E293B"
        alert_bg = "#172554"
        alert_border = "#1D4ED8"
        btn_bg = "#1E293B"
    else:
        bg = "#F8FAFC"
        panel = "#FFFFFF"
        text = "#0F172A"
        muted = "#475569"
        border = "#CBD5E1"
        alert_bg = "#EFF6FF"
        alert_border = "#93C5FD"
        btn_bg = "#FFFFFF"

    st.markdown(f"""
        <style>
        .stApp {{ background-color: {bg}; color: {text}; }}
        header[data-testid="stHeader"] {{ background: transparent !important; }}
        header[data-testid="stHeader"] * {{ color: {text} !important; fill: {text} !important; }}
        section[data-testid="stSidebar"] {{ background-color: {panel} !important; border-right: 1px solid {border}; }}
        section[data-testid="stSidebar"] * {{ color: {text} !important; }}

        /* Headings, Paragraphs & Labels */
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label, .stApp li {{
            color: {text} !important;
        }}
        .stApp small, .stCaption, [data-testid="stCaptionContainer"] * {{
            color: {muted} !important;
        }}

        /* Metric Cards */
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stMetricDelta"] {{
            color: {text} !important;
        }}

        /* Alert / Info / Tip Boxes (Fixes white-on-white banner) */
        div[data-testid="stAlert"], div[role="alert"] {{
            background-color: {alert_bg} !important;
            border: 1px solid {alert_border} !important;
            color: {text} !important;
            border-radius: 10px;
        }}
        div[data-testid="stAlert"] *, div[role="alert"] * {{
            color: {text} !important;
        }}

        /* Inputs, Textareas & Dropdowns */
        input, textarea, div[data-baseweb="select"] > div {{
            background-color: {panel} !important;
            color: {text} !important;
            border: 1px solid {border} !important;
        }}
        div[data-baseweb="select"] span, div[data-baseweb="select"] svg {{
            color: {text} !important;
            fill: {text} !important;
        }}

        /* Secondary Buttons */
        .stButton > button {{
            background-color: {btn_bg} !important;
            color: {text} !important;
            border: 1px solid {border} !important;
        }}
        </style>
    """, unsafe_allow_html=True)


# ---------------------------- AI helpers ----------------------------

def get_client(api_key):
    return genai.Client(api_key=api_key)

def extract_json(text):
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("The AI response did not contain a JSON object.")
    return json.loads(cleaned[start:end + 1])

def generate_text(client, model, prompt, contents=None, json_mode=False):
    payload = contents if contents is not None else prompt
    config = None
    if json_mode:
        config = types.GenerateContentConfig(response_mime_type="application/json")
    response = safe_generate(
        client, contents=payload, config=config
    )
    return response.text or ""

def analyze_argument(api_key, model, topic, stance, level, typed_text, audio_file):
    client = get_client(api_key)
    rubric_prompt = f"""
You are a fair school debate adjudicator and public-speaking coach.
Topic: {topic}
Student stance: {stance}
Judging level: {level}

Evaluate the student's argument. Return ONLY valid JSON with this schema:
{{
 "transcript": "transcription or supplied text",
 "overall_score": 7.5,
 "argument_scores": {{"Logic": 7, "Clarity": 8, "Evidence": 6, "Persuasiveness": 7}},
 "delivery_score": 7,
 "delivery_observations": ["Observation supported by the audio, or say not assessable from text"],
 "tone_feedback": "Specific, constructive feedback",
 "estimated_duration_sec": 30,
 "fallacy_name": "None detected or a specific fallacy",
 "fallacy_explanation": "Why it is or is not present",
 "fallacy_fix": "A practical improvement",
 "strengths": ["strength 1", "strength 2"],
 "weaknesses": ["weakness 1", "weakness 2"],
 "rebuttal": "A strong opposing-side response",
 "cross_question": "One probing question",
 "stronger_rewrite": "A stronger version preserving the student's position",
 "actionable_tip": "One specific practice task",
 "argument_map": [
   {{"claim": "main claim", "reason": "supporting reason", "evidence_needed": "what evidence would strengthen it"}}
 ]
}}

Rules:
- Score each criterion from 0 to 10, consistently and fairly.
- Do not invent studies, statistics, quotations, or citations.
- If text-only, do not claim to measure voice, pitch, confidence or vocal tone.
- If audio is supplied, describe only observable audio qualities and label uncertain judgments.
- Be encouraging but candid. Avoid generic praise.
- Distinguish factual accuracy from persuasive delivery.
- IMPORTANT: Write all feedback, explanations, fallacy descriptions, rebuttals, and coaching tips strictly in {response_lang} (keep all JSON keys in English).
"""
    contents = [rubric_prompt]
    if audio_file is not None:
        contents.append(types.Part.from_bytes(
            data=audio_file.getvalue(),
            mime_type=getattr(audio_file, "type", None) or "audio/wav"
        ))
    else:
        contents.append("Student's argument:\n" + typed_text)
    raw = generate_text(client, model, rubric_prompt, contents, json_mode=True)
    data = extract_json(raw)
    transcript = data.get("transcript") or typed_text
    words = re.findall(r"\b[\w']+\b", transcript.lower())
    duration = max(1, int(data.get("estimated_duration_sec", 30) or 30))
    data["word_count"] = len(words)
    data["wpm"] = round(len(words) / duration * 60) if words else 0
    fillers = {"um", "uh", "erm", "basically", "actually", "literally"}
    data["filler_count"] = sum(1 for word in words if word in fillers)
    return data

def chat_reply(api_key, model, topic, stance, level, messages, user_text):
    client = get_client(api_key)
    opposite = "AGAINST" if stance == "FOR" else "FOR"
    history = "\n".join(
        f"{m['role'].upper()}: {m['content']}" for m in messages[-10:]
    )
    prompt = f"""
Act as a respectful but challenging debate opponent.
Respond strictly in {response_lang}.
Motion: {topic}
Your side: {opposite}
Student's side: {stance}
Difficulty: {level}
Conversation so far:
{history}
Latest student response: {user_text}
Respond in 3-5 concise sentences. Challenge the reasoning, not the person.
Use no fabricated statistics or sources. End with one focused question.
"""
    return generate_text(client, model, prompt).strip()

def research_brief(api_key, model, topic,response_lang="English"):
    client = get_client(api_key)
    prompt = f"""
    Build a concise, balanced debate preparation brief on:"{topic}".
    CRITICAL LANGUAGE RULE:Write the ENTIRE output(every heading, bullet point, and example) strictly in {response_lang}. Do NOT write in English unless {response_lang} is English.
Prepare a debate research brief for this motion: {topic}
Return clear sections:
1. Neutral explanation of the motion
2. Three arguments FOR, each with reasoning and evidence to look for
3. Three arguments AGAINST, each with reasoning and evidence to look for
4. Likely rebuttals for both sides
5. Five cross-examination questions
6. Key terms to define
7. Possible biases or assumptions
8. A short list of search phrases the student can use to verify evidence.

IMPORTANT: Do not invent citations, publications, statistics or named studies.
Clearly label factual claims that require independent verification.
"""
    return generate_text(client, model, prompt)
# ---------------------------- UI Translation Helper ----------------------------

UI_LABELS = [
    "AI Debate & Public Speaking Studio", "Appearance", "Dark", "Light",
    "WORKSPACE", "Overview", "Debate Arena", "AI Research Lab",
    "Performance Lab", "Challenges", "Session Library",
    "Gemini API key", "Gemini model", "Practice • Reason • Persuade",
    "Think. Speak. Convince.",
    "A personal AI-powered studio to sharpen your arguments and become a more confident speaker.",
    "Practice sessions", "Average score", "Personal best", "Training status",
    "Getting started", "Building momentum", "Your workspace",
    "Record or type an argument and receive structured AI feedback.",
    "Explore both sides of a motion and prepare rebuttals.",
    "Compare attempts and discover your strongest skills.",
    "Practise with random topics and timed rounds.",
    "Recent practice",
    "Your practice history will appear here after your first evaluated debate.",
    "The Debate Arena", "Make your case. Face an opponent. Learn from every round.",
    "Debate motion", "Your position", "Judging level", "Practice format",
    "Deliver your argument", "Input method", "Type argument", "Record audio",
    "Your opening argument", "Evaluate my argument",
    "Your evaluation", "Overall score", "Words", "Estimated pace", "Filler words",
    "What worked", "What to improve", "Delivery feedback",
    "Logical fallacy check", "Stronger version of your argument",
    "Opponent's rebuttal", "Cross-examination question", "Next practice task",
    "View transcript and argument map",
    "Download evaluation report (JSON)", "Download transcript (TXT)",
    "Download evaluation report (JSON)", "Download transcript (TXT)",
    "Enter your own motion", "Generate a random motion",
    "Evaluation complete. Your result has been saved.",
    "Explore any motion from both sides before you step on stage.",
    "Enter a debate topic or motion", "Generate research brief",
    "Download research brief (PDF)", "Track your growth across sessions.",
    "Compare two attempts", "Earlier attempt", "Later attempt",
    "Score difference", "Download history (CSV)",
    "Sharpen your instincts under pressure.", "Start timed challenge",
    "Browse and review all saved practice rounds.",
    "The Orator — Student Login",
    "Sign in or create a unique student account to access your private debate workspace.",
    "Mode", "Login", "Create Unique Account",
    "Unique Username", "4-Digit PIN", "Continue",
    "Logged in as", "Logout",
    "Explore any motion from both sides before you step on stage",
    "Generate research brief",
    "Building your debate preparation brief...",
    "The Orator • An educational practice tool. AI scores and feedback are estimates, not official debate adjudications or verified research."
]


@st.cache_data(show_spinner=False)
def get_ui_translations(target_lang, api_key, model_name):
    if target_lang == "English" or not api_key:
        return {}
    client = get_client(api_key)
    merged = {}
    for i in range(0, len(UI_LABELS), 20):
        batch = UI_LABELS[i:i+20]
        try:
            prompt = (
                f"Translate each string in this JSON list into {target_lang}. "
                f"Return ONLY a valid JSON object mapping each exact English string to its {target_lang} translation.\n\n"
                f"{json.dumps(batch)}"
            )
            raw = generate_text(client, model_name, prompt, json_mode=True)
            merged.update(extract_json(raw))
        except Exception:
            continue
    return merged
                
def tr(text):
    lang = st.session_state.get("response_lang", "English")
    if lang == "English":
        return text
    translations = get_ui_translations(
        lang,
        st.session_state.get("api_key_val", ""),
        st.session_state.get("model_name", DEFAULT_MODEL),
    )
    return translations.get(text, text)

# ---------------------------- Sidebar ----------------------------

with st.sidebar:
    st.markdown("## 🎙️ The Orator 🎙️")
    st.caption(tr("AI Debate & Public Speaking Studio"))
    st.session_state.theme = st.selectbox(
        tr("Appearance"), ["Dark", "Light"],
        index=0 if st.session_state.theme == "Dark" else 1,
        format_func=tr
    )
    apply_theme(st.session_state.theme)

    st.divider()
    lang_choice = st.selectbox(
        "🌐 AI Output Language",
        ["English", "Hindi", "Hinglish", "Bengali", "Tamil", "Telugu", "Marathi", "Gujarati", "Punjabi", "French", "Spanish", "Custom..."],
        index=0,
    )
    response_lang = st.text_input("Type Any Language", value="Urdu").strip() if lang_choice == "Custom..." else lang_choice
    st.session_state.response_lang = response_lang

    st.divider()
    page = st.radio(
        tr("WORKSPACE"),
        ["Overview", "Debate Arena", "AI Research Lab", "Performance Lab", "Challenges", "Session Library"],
        format_func=tr,
        label_visibility="visible"
    )
    st.divider()
    api_key = st.text_input(
        tr("Gemini API key"),
        type="password",
        value=os.getenv("GEMINI_API_KEY", ""),
        help="Used only for AI requests. You can set GEMINI_API_KEY as an environment variable."
    )
    st.session_state.api_key_val = api_key
    model_name = st.text_input(
        tr("Gemini model"),
        value=st.session_state.model_name,
        help="Default: gemini-3.5-flash-lite. Change this if your account uses another supported model."
    )
    st.session_state.model_name = model_name.strip() or DEFAULT_MODEL
    st.caption("Your API key is not saved in the SQLite session database.")
    st.divider()
    st.caption(tr("Practice • Reason • Persuade"))

apply_theme(st.session_state.theme)
# ---------------------------- Shared helpers ----------------------------

def require_api_key():
    if not api_key:
        st.error("Add your Gemini API key in the sidebar to use AI features.")
        return False
    return True

def render_hero(title, subtitle, eyebrow="The Orator"):
    st.markdown(
        f'<div class="hero"><div class="section-note">{eyebrow}</div>'
        f'<h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True
    )

def render_analysis(data):
    st.subheader(tr("Your evaluation"))
    a, b, c, d = st.columns(4)
    a.metric(tr("Overall score"), f"{float(data.get('overall_score', 0)):.1f}/10")
    b.metric(tr("Words"), data.get("word_count", 0))
    c.metric(tr("Estimated pace"), f"{data.get('wpm', 0)} WPM")
    d.metric(tr("Filler words"), data.get("filler_count", 0))
    rubric = data.get("argument_scores", {})
    if rubric:
        rubric_df = pd.DataFrame(
            [{"Criterion": k, "Score": float(v)} for k, v in rubric.items()]
        )
        chart = alt.Chart(rubric_df).mark_bar(
            cornerRadiusEnd=5
        ).encode(
            x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 10])),
            y=alt.Y("Criterion:N", sort="-x"),
            tooltip=["Criterion", "Score"]
        ).properties(height=190, title="Argument rubric")
        st.altair_chart(chart, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown(f"#### {tr('What worked')}")
        for item in data.get("strengths", []):
            st.success(item)
    with right:
        st.markdown(f"#### {tr('What to improve')}")
        for item in data.get("weaknesses", []):
            st.warning(item)

    st.markdown(f"#### {tr('Delivery feedback')}")
    st.write(data.get("tone_feedback", "No delivery feedback returned."))
    for item in data.get("delivery_observations", []):
        st.write("• " + str(item))

    st.markdown(f"#### {tr('Logical fallacy check')}")
    st.write(f"**{data.get('fallacy_name', 'Not specified')}**")
    st.write(data.get("fallacy_explanation", ""))
    st.info(data.get("fallacy_fix", ""))
    st.markdown(f"#### {tr('Stronger version of your argument')}")
    st.write(data.get("stronger_rewrite", ""))
    st.markdown(f"#### {tr("Opponent's rebuttal")}")
    st.write(data.get("rebuttal", ""))
    st.markdown(f"#### {tr('Cross-examination question')}")
    st.write(data.get("cross_question", ""))
    st.markdown(f"#### {tr('Next practice task')}")
    st.write(data.get("actionable_tip", ""))

    with st.expander("View transcript and argument map"):
        st.write(data.get("transcript", ""))
        mapping = data.get("argument_map", [])
        if mapping:
            st.dataframe(pd.DataFrame(mapping), use_container_width=True, hide_index=True)

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "topic": st.session_state.latest_topic,
        "stance": st.session_state.latest_stance,
        "mode": st.session_state.latest_mode,
        "evaluation": data,
    }
    st.download_button(
        "⬇️ Download evaluation report (JSON)",
        data=json.dumps(report, indent=2, ensure_ascii=False),
        file_name="The Orator_evaluation.json",
        mime="application/json",
        key="download_json_report"
    )
    st.download_button(
        "⬇️ Download transcript (TXT)",
        data=data.get("transcript", ""),
        file_name="The Orator_transcript.txt",
        mime="text/plain",
        key="download_txt_transcript"
    )

# ---------------------------- Overview ----------------------------
if "current_user" not in st.session_state:
    st.session_state.current_user = None

if st.session_state.current_user is None:
    st.markdown(f"## 🎙️ {tr('The Orator — Student Login')}")
    st.caption(tr("Sign in or create a unique student account to access your private debate workspace."))
    auth_mode = st.radio(tr("Mode"), ["Login", "Create Unique Account"], format_func=tr, horizontal=True)
    in_user = st.text_input(tr("Unique Username"), placeholder="e.g., student_01")
    in_pin = st.text_input(tr("4-Digit PIN"), type="password", max_chars=8)

    if st.button(tr("Continue"), type="primary", use_container_width=True):

        if auth_mode == "Create Unique Account":
            ok, msg = register_user(in_user, in_pin)
            if ok:
                st.session_state.current_user = in_user.strip().lower()
                st.success(msg)
                st.rerun()
            else:
                st.error(msg)
        else:
            if verify_user(in_user, in_pin):
                st.session_state.current_user = in_user.strip().lower()
                st.rerun()
            else:
                st.error("Invalid username or PIN.")
    st.stop()
else:
    with st.sidebar:
        st.divider()
        st.success(f"👤 Logged in as **{st.session_state.current_user}**")
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.current_user = None
            st.rerun()
if page == "Overview":
    render_hero(
        tr("Think. Speak. Convince."),
        tr("A personal AI-powered studio to sharpen your arguments and become a more confident speaker.")
    )
    history = load_sessions()
    total = len(history)
    avg = float(history["score"].mean()) if total else 0
    best = float(history["score"].max()) if total else 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(tr("Practice sessions"), total)
    c2.metric(tr("Average score"), f"{avg:.1f}/10" if total else "—")
    c3.metric(tr("Personal best"), f"{best:.1f}/10" if total else "—")
    c4.metric(tr("Training status"), tr("Getting started") if total < 3 else tr("Building momentum"))
    st.markdown(f"### {tr('Your workspace')}")
    tiles = [
        ("🎤", "Debate Arena", "Record or type an argument and receive structured AI feedback."),
        ("🧠", "AI Research Lab", "Explore both sides of a motion and prepare rebuttals."),
        ("📊", "Performance Lab", "Compare attempts and discover your strongest skills."),
        ("🏆", "Challenges", "Practise with random topics and timed rounds."),
    ]
    cols = st.columns(2)
    for i, (emoji, title, desc) in enumerate(tiles):
        with cols[i % 2]:
            st.markdown(
                f'<div class="small-card"><div class="kicker">{emoji} {tr("WORKSPACE")}</div>'
                f'<div class="value">{tr(title)}</div><p>{tr(desc)}</p></div>',
                unsafe_allow_html=True
            )
            st.write("")
    if total:
        st.markdown(f"### {tr('Recent practice')}")
        st.dataframe(history[["created_at", "topic", "stance", "score", "mode"]].head(5),
                     use_container_width=True, hide_index=True)
    else:
        st.info(tr("Your practice history will appear here after your first evaluated debate."))
    st.caption("Scores are coaching estimates generated by AI, not official competition results.")

# ---------------------------- Debate Arena ----------------------------

elif page == "Debate Arena":
    render_hero(tr("The Debate Arena"), tr("Make your case. Face an opponent. Learn from every round."))
    topic_presets = [
        "Social media should be restricted for students under 16",
        "Artificial intelligence will create more jobs than it replaces",
        "Schools should replace some exams with project-based assessment",
        "Online learning can be as effective as classroom learning",
        "Students should be allowed to use AI tools for schoolwork",
        "Custom topic"
    ]
    selected = st.selectbox(tr("Debate motion"), topic_presets)
    topic = st.text_input(tr("Enter your own motion"), value="Electric vehicles should be encouraged over petrol vehicles") if selected == "Custom topic" else selected
    c1, c2 = st.columns(2)
    with c1:
        stance_label = st.radio(tr("Your position"), ["FOR the motion", "AGAINST the motion"], horizontal=True)
    with c2:
        level = st.selectbox(tr("Judging level"), ["Beginner", "School level", "Advanced"])
    stance = "FOR" if stance_label.startswith("FOR") else "AGAINST"
    mode = st.radio(tr("Practice format"), ["Speech evaluation", "Impromptu challenge"], horizontal=True)

    if mode == "Impromptu challenge":
        if st.button(f"🎲 {tr('Generate a random motion')}"):
            topics = [
                "Public transport should be free for students",
                "Homework should be limited on weekends",
                "Space exploration deserves greater public investment",
                "Technology makes people less independent",
                "Community service should be part of school education",
                "Books are more valuable than digital media"
            ]
            st.session_state.selected_topic = random.choice(topics)
        if st.session_state.selected_topic:
            st.info("Your challenge: " + st.session_state.selected_topic)
            topic = st.session_state.selected_topic

    st.markdown(f"### {tr('Deliver your argument')}")
    input_mode = st.radio(tr("Input method"), ["Type argument", "Record audio"], format_func=tr, horizontal=True)
    typed_text, audio_file = "", None
    if input_mode == "Type argument":
        typed_text = st.text_area(tr("Your opening argument"), height=190, placeholder="State your claim, explain your reasoning, and support it with evidence...")
        st.caption(f"{len(typed_text.split())} words")
    else:
        audio_file = st.audio_input(tr("Record audio"))
        if audio_file:
            st.audio(audio_file)
            st.caption("Audio is sent to Gemini for analysis when you submit. Check the model's audio support if this fails.")

    uploaded_video = st.file_uploader(
        "Optional: upload a practice video for replay (MP4/MOV)",
        type=["mp4", "mov"],
        help="Video is available for playback in this session; this app does not perform automated visual body-language analysis."
    )
    if uploaded_video:
        st.video(uploaded_video)

    if st.button(f"⚖️ {tr('Evaluate my argument')}", type="primary", use_container_width=True):
        if not require_api_key():
            pass
        elif not topic.strip():
            st.warning("Enter a debate motion first.")
        elif input_mode == "Type argument" and not typed_text.strip():
            st.warning("Write your argument before submitting.")
        elif input_mode == "Record audio" and audio_file is None:
            st.warning("Record an audio argument before submitting.")
        else:
            try:
                with st.spinner("Your AI adjudicator is reviewing the argument..."):
                    result = analyze_argument(
                        api_key, st.session_state.model_name, topic, stance,
                        level, typed_text, audio_file
                    )
                    st.session_state.latest_data = result
                    st.session_state.latest_topic = topic
                    st.session_state.latest_stance = stance
                    st.session_state.latest_mode = mode
                    st.session_state.chat_messages = []
                    save_session(topic, stance, mode, result)
                st.success("Evaluation complete. Your result has been saved.")
            except Exception as exc:
                st.error(f"Could not complete the evaluation: {exc}")
                st.caption("Check your API key, model name, internet connection and Gemini API quota.")

    if st.session_state.latest_data:
        render_analysis(st.session_state.latest_data)
        st.divider()
        st.markdown("### ⚔️ Challenge the AI opponent")
        st.caption("The AI argues the opposite side. This is a practice simulation, not a human judge.")
        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])
        user_message = st.chat_input("Respond to the opponent...")
        if user_message:
            st.session_state.chat_messages.append({"role": "user", "content": user_message})
            if require_api_key():
                try:
                    with st.spinner("The opponent is preparing a response..."):
                        answer = chat_reply(
                            api_key, st.session_state.model_name,
                            st.session_state.latest_topic,
                            st.session_state.latest_stance,
                            level, st.session_state.chat_messages[:-1],
                            user_message
                        )
                    st.session_state.chat_messages.append({"role": "assistant", "content": answer})
                    st.rerun()
                except Exception as exc:
                    st.error(f"Opponent response failed: {exc}")

# ---------------------------- AI Research Lab ----------------------------

elif page == "AI Research Lab":
    render_hero(tr("AI Research Lab"), tr("Explore any motion from both sides before you step on stage"))
    research_topic = st.text_input(tr("Debate motion"), value="Artificial intelligence should be regulated in education")
    if st.button(f"🧠{tr(' Generate research brief')}", type="primary"):
        if require_api_key():
            try:
                with st.spinner(tr("Building your debate preparation brief...")):
                    st.session_state.research_result = research_brief(
                        api_key, st.session_state.model_name, research_topic,response_lang
                    )
            except Exception as exc:
                st.error(f"Research brief failed: {exc}")
    if st.session_state.research_result:
        st.markdown(st.session_state.research_result)
        pdf_bytes = create_brief_pdf(research_topic,st.session_state.research_result)
        st.download_button(
            label=f"📄{tr(' Download research brief (PDF)')}",
            data=pdf_bytes,
            file_name="The_Orator_Research_Brief.pdf",
            mime="application/pdf"
        )
        
        st.warning(tr("AI-generated research suggestions are not verified citations. Independently check every statistic, quotation and factual claim before using it in a competition."))

# ---------------------------- Performance Lab ----------------------------

elif page == "Performance Lab":
    render_hero(tr("Performance Lab"), tr("Track your growth across sessions."))
    history = load_sessions()
    if history.empty:
        st.info("Complete at least one evaluated debate to unlock your analytics.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric(tr("Practice sessions"), len(history))
        c2.metric(tr("Average score"), f"{history['score'].mean():.1f}/10")
        c3.metric(tr("Personal best"), f"{history['score'].max():.1f}/10")
        plot_df = history.sort_values("id")
        line = alt.Chart(plot_df).mark_line(point=True).encode(
            x=alt.X("id:Q", title="Practice session"),
            y=alt.Y("score:Q", title="Overall score", scale=alt.Scale(domain=[0, 10])),
            tooltip=["created_at", "topic", "score"]
        ).properties(height=280, title="Score progression")
        st.altair_chart(line, use_container_width=True)
        metric_names = ["logic", "clarity", "evidence", "persuasion", "delivery"]
        available = [m for m in metric_names if history[m].notna().any()]
        if available:
            latest = history.head(1)[available].melt(var_name="Skill", value_name="Score")
            bars = alt.Chart(latest).mark_bar(cornerRadiusEnd=5).encode(
                x=alt.X("Score:Q", scale=alt.Scale(domain=[0, 10])),
                y=alt.Y("Skill:N", sort="-x"),
                tooltip=["Skill", "Score"]
            ).properties(height=220, title="Latest skill breakdown")
            st.altair_chart(bars, use_container_width=True)

        st.subheader("🎙️ Take 1 vs. Take 2 — Vocal Energy & Waveform Comparison")
    c_t1, c_t2 = st.columns(2)
    with c_t1:
        take1_audio = st.audio_input("Record Take 1 (Initial Attempt)", key="take1")
    with c_t2:
        take2_audio = st.audio_input("Record Take 2 (After AI Coaching)", key="take2")
    
    if take1_audio and take2_audio:
        d1, e1, p1, w1 = analyze_wav_audio(take1_audio.getvalue())
        d2, e2, p2, w2 = analyze_wav_audio(take2_audio.getvalue())
    
        min_len = min(len(w1), len(w2))
        df_wave = pd.DataFrame({
            "Time Step": list(range(min_len)) * 2,
            "Amplitude": w1[:min_len] + w2[:min_len],
            "Take": ["Take 1 (Cyan)"] * min_len + ["Take 2 (Orange)"] * min_len
        })
    
        wave_chart = alt.Chart(df_wave).mark_line(strokeWidth=1.8).encode(
            x=alt.X("Time Step:Q", axis=None),
            y=alt.Y("Amplitude:Q", axis=None),
            color=alt.Color("Take:N", scale=alt.Scale(
                domain=["Take 1 (Cyan)", "Take 2 (Orange)"],
                range=["#00E5FF", "#FF7A00"]
            ))
        ).properties(height=220).configure_view(strokeWidth=0, fill="#050811")
    
        st.altair_chart(wave_chart, use_container_width=True)
    
        st.markdown("### Take 1 vs. Take 2 Performance Comparison")
        comp_df = pd.DataFrame({
            "Metric": ["Duration", "Average Vocal Energy", "Peak Projection"],
            "Take 1 (Cyan)": [f"{d1}s", e1, p1],
            "Take 2 (Orange)": [f"{d2}s", e2, p2]
        })
        st.table(comp_df)
    
        verdict = "Take 2 (Stronger Vocal Energy & Projection)" if (e2 + p2) >= (e1 + p1) else "Take 1 (Higher Initial Vocal Energy)"
        st.success(f"🏅 **Verdict:** {verdict}")
        st.markdown(f"###{tr( "Compare two attempts")}")
        if not history.empty:
            if "id" not in history.columns:
                history = history.reset_index(drop=True)
                history["id"] = history.index + 1
            ids = history["id"].tolist()
        else:
            ids = []

        if len(ids) >= 2:
            first_id = st.selectbox(tr("Earlier attempt"), ids, index=max(0, len(ids)-2), format_func=lambda x: f"Session #{x}")
            second_id = st.selectbox(tr("Later attempt"), ids, index=len(ids)-1, format_func=lambda x: f"Session #{x}")
            first = history[history["id"] == first_id].iloc[0]
            second = history[history["id"] == second_id].iloc[0]
            delta=float(second.score)-float(first.score)
            st.metric(tr("Score difference"), f"{delta:+.1f} points")
            compare = pd.DataFrame({
                "Attempt": ["Earlier", "Later"],
                "Score": [first.score, second.score]
            })
            st.bar_chart(compare.set_index("Attempt"))
        else:
            st.caption("Complete another attempt to compare two sessions.")
        st.markdown("### Session data")
        st.dataframe(history[["created_at", "topic", "stance", "mode", "score", "logic", "clarity", "evidence", "persuasion", "delivery"]],
                     use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Export practice history (CSV)",
            data=history.to_csv(index=False).encode("utf-8"),
            file_name="The Orator_history.csv",
            mime="text/csv"
        )

# ---------------------------- Challenges ----------------------------

elif page == "Challenges":
    render_hero(tr("Challenges"), tr("Sharpen your instincts under pressure."))
    challenge_topics = [
        "Should school uniforms be optional?",
        "Should cities prioritize cycling over private cars?",
        "Is reading fiction as valuable as reading non-fiction?",
        "Should students help design school rules?",
        "Does technology improve creativity?",
        "Should public libraries receive more funding?"
    ]
    if "challenge_topic" not in st.session_state:
        st.session_state.challenge_topic = random.choice(challenge_topics)
    st.markdown("### ⚡ Impromptu challenge")
    st.markdown(f"## {st.session_state.challenge_topic}")
    st.caption("Suggested format: 1 minute to prepare, then deliver a 60–90 second argument.")
    if st.button("Next random challenge"):
        st.session_state.challenge_topic = random.choice(challenge_topics)
        st.rerun()
    st.markdown("### Practice checklist")
    st.checkbox("I stated a clear position")
    st.checkbox("I gave at least two reasons")
    st.checkbox("I supported a claim with an example or evidence")
    st.checkbox("I considered the opposing viewpoint")
    st.checkbox("I finished with a memorable conclusion")
    st.info("For a scored evaluation, copy the challenge motion into the Debate Arena and submit your speech.")

# ---------------------------- Session Library ----------------------------

elif page == "Session Library":
    render_hero(tr("Session Library"), tr("Browse and review all saved practice rounds"))
    history = load_sessions()
    if history.empty:
        st.info("No saved sessions yet. Your evaluated debates will appear here.")
    else:
        search = st.text_input("Search by topic")
        view = history.copy()
        if search:
            view = view[view["topic"].str.contains(search, case=False, na=False)]
        st.dataframe(
            view[["id", "created_at", "topic", "stance", "mode", "score"]],
            use_container_width=True, hide_index=True
        )
        chosen_id = st.selectbox("View a saved evaluation", view["id"].tolist()) if not view.empty else None
        if chosen_id is not None:
            row = view[view.id == chosen_id].iloc[0]
            st.markdown(f"### {row['topic']}")
            st.write(f"**Position:** {row['stance']} · **Score:** {row['score']}/10")
            saved = json.loads(row["feedback_json"])
            st.json(saved)
        st.caption("The SQLite database is stored beside app.py. Back it up if you want to preserve your history.")

# ---------------------------- Footer ----------------------------

st.divider()
st.caption(
    "The Orator · An educational practice tool. AI scores and feedback are estimates, "
    "not official debate adjudications or verified research."
)
