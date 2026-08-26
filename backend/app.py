import base64
import requests
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)   # frontend에서 호출 가능하도록 허용

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFALUT_MODEL = "qwen2.5vl:7b"

PROMPT = """이 이미지 안에 있는 모든 텍스트를 정확히 그대로 추출해줘.
규칙:
1. 원문 그대로 옮겨 적을 것 (요약/의역 금지)
2. 특수문자, 기호, 이모지, 문장부호는 하나도 빠뜨리지 말고 그대로 표기할 것
3. 줄바꿈이나 문단 구분도 원본 레이아웃과 최대한 비슷하게 유지할 것
4. 텍스트 외의 설명, 인사말, 코멘트는 절대 추가하지 말고 추출한 텍스트만 출력할 것
"""

@app.route("api/health", method=["GET"])
def health():
    """Ollama run 확인용"""
    try:
        r = requests.get("http://localhost:11434", timeout=3)
        return jsonify({"ollama": "ok" if r.status_code == 200 else "unknown"})
    except requests.exceptions.ConnectionError:
        return jsonify({"ollama": "down"}), 503


@app.route("/api/extract", methods=["POST"])
def extract():
    if "image" not in requests.files:
        return jsonify({"error": "image 파일이 없습니다."}), 400

    file = requests.files["image"]
    model = requests.form.get("model", DEFALUT_MODEL)
    image_b64 = base64.b64encode(file.read()).decode("utf-8")

    payload = {
        "model": model,
        "prompt": PROMPT,
        "images": [image_b64],
        "stream": False,
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=300)
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        return jsonify({
            "error": "Ollama 서버에 연결할 수 없습니다. 'ollama serve' 또는 Ollama 앱을 실행해주세요."
        }), 503
    except requests.exceptions.HTTPError:
        return jsonify({
            "error": f"모델 호출 실패. 'ollama pull {model}' 명령으로 모델을 먼저 받았는지 확인하세요."
        }), 502

    data = requests.json()
    text = data.get("response", "").strip()
    return jsonify({"text": text, "model": model})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)