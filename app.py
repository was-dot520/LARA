
import os
import torch

from flask import Flask, request, jsonify
from flask_cors import CORS

from ai_generate import load_model, generate


app = Flask(__name__)
CORS(app)

model = None
tokenizer = None
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def initialize_lara():
    global model, tokenizer

    print("Загрузка LARA...")

    model, tokenizer = load_model(device)

    print("LARA готова!")


@app.route("/")
def home():
    return """
    <h1>LARA</h1>
    <p>Сервер искусственного интеллекта запущен.</p>
    <p>Проверка: <a href="/health">/health</a></p>
    """


@app.route("/health")
def health():
    return jsonify({
        "status": "online",
        "model_loaded": model is not None
    })


@app.route("/chat", methods=["POST"])
def chat():
    if model is None or tokenizer is None:
        return jsonify({
            "error": "Модель ещё не загружена"
        }), 503

    data = request.get_json(silent=True) or {}
    message = data.get("message", "").strip()

    if not message:
        return jsonify({
            "error": "Пустое сообщение"
        }), 400

    try:
        response = generate(
            model,
            tokenizer,
            message,
            max_new_tokens=50
        )

        if response.startswith(message):
            response = response[len(message):]

        return jsonify({
            "response": response.strip()
        })

    except Exception as error:
        print("Ошибка генерации:", error)

        return jsonify({
            "error": "Не удалось создать ответ"
        }), 500


if __name__ == "__main__":
    initialize_lara()

    port = int(os.environ.get("PORT", 10000))

    app.run(
        host="0.0.0.0",
        port=port
    )
