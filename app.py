"""
app.py — Hate Speech Detection Flask App
6 Categories: age, ethnicity, gender, not_cyberbullying, other_cyberbullying, religion

Run karo:
  python app.py
  → http://localhost:5000
"""

import os
import uuid
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['SECRET_KEY']         = 'hatespeech-bilstm-v2'
app.config['UPLOAD_FOLDER']      = 'static/uploads'


IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'webp', 'bmp'}
VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'webm', 'flv'}

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def allowed_file(filename, allowed_set):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_set

# ─── PAGES ────────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/text')
def text_page():
    return render_template('text_analysis.html')

@app.route('/media')
def media_page():
    return render_template('media_analysis.html')

# ─── API: TEXT ────────────────────────────────────────────────────────────────

@app.route('/api/predict/text', methods=['POST'])
def api_text():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "Text provide karein"}), 400
    text = data['text'].strip()
    if len(text) < 3:
        return jsonify({"error": "Thoda lamba text likhein"}), 400
    try:
        from utils.predictor import predict_text
        result = predict_text(text)
        return jsonify({"success": True, "result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ─── API: IMAGE ───────────────────────────────────────────────────────────────

@app.route('/api/predict/image', methods=['POST'])
def api_image():
    if 'file' not in request.files:
        return jsonify({"error": "Image file upload karein"}), 400
    file = request.files['file']
    if not allowed_file(file.filename, IMAGE_EXTENSIONS):
        return jsonify({"error": "PNG, JPG, WEBP etc. allowed hain"}), 400
    ext      = file.filename.rsplit('.', 1)[1].lower()
    filename = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)
    try:
        from utils.predictor import predict_image
        result = predict_image(filepath)
        return jsonify({"success": True, "result": result})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        if os.path.exists(filepath):
            os.remove(filepath)

# ─── API: VIDEO ───────────────────────────────────────────────────────────────

@app.route('/api/predict/video', methods=['POST'])
def api_video():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "Video file upload karein"}), 400
        file = request.files['file']
        if not file.filename or not allowed_file(file.filename, VIDEO_EXTENSIONS):
            return jsonify({"error": "Valid video file (MP4/AVI/MOV) select karein"}), 400
        if len(file.read()) > 20 * 1024 * 1024:  # 20MB limit
            return jsonify({"error": "File too large. Max 20MB video allowed"}), 400
        file.seek(0)  # Reset file pointer
        ext      = file.filename.rsplit('.', 1)[1].lower()
        filename = f"{uuid.uuid4().hex}.{ext}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        from utils.predictor import predict_video
        result = predict_video(filepath)
        os.remove(filepath)
        return jsonify({"success": True, "result": result})
    except Exception as e:
        return jsonify({"error": f"Video error: {str(e)} (Disk space? Try <10MB)"}), 500

# ─── API: BATCH ───────────────────────────────────────────────────────────────

@app.route('/api/predict/batch', methods=['POST'])
def api_batch():
    data = request.get_json()
    if not data or 'texts' not in data:
        return jsonify({"error": "texts array provide karein"}), 400
    texts = [t for t in data['texts'][:20] if t.strip()]
    try:
        from utils.predictor import predict_text
        results = [{"text": t[:100], "result": predict_text(t)} for t in texts]
        return jsonify({"success": True, "results": results})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ─── HEALTH ───────────────────────────────────────────────────────────────────

@app.route('/api/health')
def health():
    ready = os.path.exists('models/bilstm_model.keras') or \
            os.path.exists('models/bilstm_best.keras')
    return jsonify({
        "status": "ok",
        "model_ready": ready,
        "categories": 6,
        "message": "Ready hai!" if ready else "Pehle chalao: python train_model.py"
    })

if __name__ == '__main__':
    print("\n" + "="*50)
    print("  🛡️  Hate Speech Detection — 6 Categories")
    print("="*50)
    print("  🌐  http://localhost:5000")
    print("  📝  http://localhost:5000/text")
    print("  🖼️   http://localhost:5000/media")
    print("="*50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
