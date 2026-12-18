
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 16 * 1024


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "name": "LARA",
        "status": "online",
        "version": "0.1.0"
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Некорректный запрос"
        }), 400

    message = data.get("message")

    if not isinstance(message, str):
        return jsonify({
            "error": "Сообщение должно быть текстом"
        }), 400

    message = message.strip()

    if not message:
        return jsonify({
            "error": "Сообщение пустое"
        }), 400

    if len(message) > 4000:
        return jsonify({
            "error": "Сообщение слишком длинное"
        }), 400

    return jsonify({
        "reply": "Привет! Я Лара. Моя нейросеть пока обучается.",
        "received": message
    })


@app.errorhandler(413)
def too_large(error):
    return jsonify({
        "error": "Запрос слишком большой"
    }), 413


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=10000,
        debug=False
    )
