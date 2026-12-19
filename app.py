
import os

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

from ai_chat import LaraChat


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
CORS(app)

lara = None


@app.route("/")
def home():
    return send_from_directory(
        BASE_DIR,
        "frontend_index.html"
    )


@app.route("/frontend_style.css")
def styles():
    return send_from_directory(
        BASE_DIR,
        "frontend_style.css"
    )


@app.route("/frontend_app.js")
def javascript():
    return send_from_directory(
        BASE_DIR,
        "frontend_app.js"
    )


@app.route("/health")
def health():
    return jsonify({
        "status": "online",
        "model_loaded": lara is not None
    })


@app.route("/chat", methods=["POST"])
def chat():
    global lara

    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({
            "error": "Пустое сообщение"
        }), 400

    try:
        if lara is None:
            print("Первый запуск LARA...")
            lara = LaraChat()

        response = lara.send_message(message)

        return jsonify({
            "response": response
        })

    except Exception as error:
        print("Ошибка LARA:", error)

        return jsonify({
            "error": "Не удалось получить ответ от LARA"
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))

    app.run(
        host="0.0.0.0",
        port=port
    )
