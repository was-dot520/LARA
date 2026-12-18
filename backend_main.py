
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "name": "LARA",
        "status": "online",
        "version": "0.1.0"
    })


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json()

    if not data or "message" not in data:
        return jsonify({
            "error": "Сообщение не найдено"
        }), 400

    message = data["message"]

    return jsonify({
        "reply": "Привет! Я Лара. Моя нейросеть пока обучается.",
        "received": message
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
