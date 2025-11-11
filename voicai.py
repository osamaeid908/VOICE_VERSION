# ============================================================
# Project: WikiVoice - Arabic Speech-to-Text Engine for Wikimedia
# ------------------------------------------------------------
# Description:
# This proof-of-concept (POC) system automatically transcribes Arabic
# audio files and generates caption text that can be added to
# Arabic Wikipedia articles (or other Wikimedia projects) as subtitles
# or accessibility captions.
#
# Designed for Wikimedia environments — supports integration with
# Wikimedia Commons audio/video files and Wikipedia Arabic articles.
#
# Author: OpenAI GPT-5
# License: MIT
# ============================================================

import os
import re
import tempfile
import requests
from flask import Flask, request, jsonify, render_template_string
import torch
import whisper
from bs4 import BeautifulSoup

# ---------------------- Configuration -----------------------
WIKIVOICE_VERSION = "1.1.0"
MODEL_NAME = "medium"  # Alternatives: small, medium, large
LANGUAGE = "ar"
UPLOAD_FOLDER = tempfile.gettempdir()
AR_WIKIPEDIA_API = "https://ar.wikipedia.org/w/api.php"

device = "cuda" if torch.cuda.is_available() else "cpu"
model = whisper.load_model(MODEL_NAME, device=device)

# ---------------------- Core Speech Logic -------------------

def transcribe_audio(file_path: str) -> dict:
    """Transcribe Arabic audio to text."""
    result = model.transcribe(file_path, language=LANGUAGE, fp16=False)
    return {
        "language": LANGUAGE,
        "transcription": result.get("text", "").strip(),
        "segments": [
            {
                "start": seg["start"],
                "end": seg["end"],
                "text": seg["text"].strip()
            }
            for seg in result.get("segments", [])
        ]
    }

# ---------------------- Wikipedia Utilities -----------------

def get_arabic_wiki_article(title: str) -> str:
    """Fetch article content from Arabic Wikipedia."""
    params = {
        "action": "query",
        "format": "json",
        "titles": title,
        "prop": "extracts",
        "explaintext": True
    }
    response = requests.get(AR_WIKIPEDIA_API, params=params)
    data = response.json()
    pages = data.get("query", {}).get("pages", {})
    for _, page in pages.items():
        return page.get("extract", "")
    return ""

def clean_caption_text(text: str) -> str:
    """Clean Arabic caption text before adding to Wikipedia."""
    text = re.sub(r'\s+', ' ', text)
    text = text.strip().replace('"', '“')
    return text

def generate_caption_markup(transcription: str, article_title: str) -> str:
    """Generate Wikitext caption snippet for Wikipedia article."""
    clean_text = clean_caption_text(transcription)
    caption_snippet = f"""
<!-- WikiVoice Auto-Generated Caption -->
<div class="wikivoice-caption" lang="ar" dir="rtl" style="font-size:90%; background:#f9f9f9; border:1px solid #ccc; padding:6px; margin:5px 0;">
🎧 <b>نص تفريغ صوتي:</b><br>
{clean_text}
<br><small>تم إنشاؤه باستخدام WikiVoice v{WIKIVOICE_VERSION}</small>
</div>
"""
    return caption_snippet.strip()

# ---------------------- Web Interface (POC) -----------------

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
    <meta charset="UTF-8">
    <title>WikiVoice | محرك تحويل الصوت إلى نص لويكيبيديا العربية</title>
    <style>
        body { font-family: 'Tajawal', sans-serif; background: #fafafa; color: #222; padding: 20px; direction: rtl; }
        .container { max-width: 900px; margin: auto; background: white; padding: 25px; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
        h1 { color: #007BFF; text-align: center; }
        input[type=file], input[type=text] { width: 100%; padding: 10px; border-radius: 8px; border: 1px solid #ddd; margin: 10px 0; }
        button { background: #007BFF; color: white; border: none; padding: 10px 20px; border-radius: 8px; cursor: pointer; }
        button:hover { background: #0056b3; }
        .result { margin-top: 20px; background: #f1f1f1; padding: 15px; border-radius: 8px; }
        pre { background: #fff; padding: 10px; border-radius: 6px; overflow-x: auto; white-space: pre-wrap; word-break: break-word; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🎙️ WikiVoice - تفريغ الصوت إلى نص لويكيبيديا العربية</h1>
        <form method="post" enctype="multipart/form-data">
            <label>عنوان المقالة في ويكيبيديا العربية:</label>
            <input type="text" name="title" placeholder="مثال: القدس" required>
            <label>ارفع ملف صوتي (MP3 أو WAV):</label>
            <input type="file" name="audio" accept="audio/*" required>
            <button type="submit">بدء التحويل</button>
        </form>

        {% if result %}
        <div class="result">
            <h3>النص المستخرج من الصوت:</h3>
            <pre>{{ result.transcription }}</pre>

            <h3>المقالة الحالية:</h3>
            <pre>{{ article_content[:800] }}...</pre>

            <h3>مقتطف الويكيتكست الجاهز للإضافة:</h3>
            <pre>{{ caption_markup }}</pre>
        </div>
        {% endif %}
    </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    caption_markup = None
    article_content = ""
    if request.method == "POST":
        title = request.form.get("title", "").strip()
        if "audio" not in request.files:
            return "❌ لم يتم تحميل أي ملف صوتي.", 400
        file = request.files["audio"]
        if file.filename == "":
            return "❌ اسم الملف غير صالح.", 400

        file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(file_path)
        result = transcribe_audio(file_path)
        article_content = get_arabic_wiki_article(title)
        caption_markup = generate_caption_markup(result["transcription"], title)
        os.remove(file_path)
    return render_template_string(HTML_TEMPLATE, result=result, caption_markup=caption_markup, article_content=article_content)

@app.route("/api/transcribe", methods=["POST"])
def api_transcribe():
    """API endpoint for Wikimedia bots/integrations."""
    title = request.form.get("title", "").strip()
    if "audio" not in request.files:
        return jsonify({"error": "Missing audio file."}), 400
    file = request.files["audio"]
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(file_path)
    result = transcribe_audio(file_path)
    caption_markup = generate_caption_markup(result["transcription"], title)
    os.remove(file_path)
    return jsonify({
        "article_title": title,
        "transcription": result["transcription"],
        "wiki_caption_snippet": caption_markup
    })

# ---------------------- Entry Point -------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8002))
    print(f"🚀 WikiVoice v{WIKIVOICE_VERSION} running for Arabic Wikipedia at http://127.0.0.1:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
