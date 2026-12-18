
import os

from ai_tokenizer import LaraTokenizer


TRAINING_FILE = "training.txt"
TOKENIZER_FILE = "lara_tokenizer.json"


def prepare():
    print("=== Подготовка LARA ===")

    if not os.path.exists(TRAINING_FILE):
        raise FileNotFoundError(
            f"Не найден файл {TRAINING_FILE}"
        )

    with open(
        TRAINING_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        text = file.read()

    if len(text.strip()) < 100:
        raise ValueError(
            "Слишком мало обучающего текста"
        )

    print(f"Размер текста: {os.path.getsize(TRAINING_FILE)} байт")

    print("Создаю токенизатор...")
    tokenizer = LaraTokenizer()

    print("Обучаю токенизатор...")
    tokenizer.train([TRAINING_FILE])

    print("Сохраняю токенизатор...")
    tokenizer.save(TOKENIZER_FILE)

    print("Загружаю сохранённый токенизатор...")

    loaded_tokenizer = LaraTokenizer()
    loaded_tokenizer.load(TOKENIZER_FILE)

    print("Проверяю токенизатор...")

    test_text = "Привет! Я Лара."
    encoded = loaded_tokenizer.encode(test_text)
    decoded = loaded_tokenizer.decode(encoded)

    if decoded != test_text:
        raise RuntimeError(
            f"Ошибка проверки!\n"
            f"Ожидалось: {repr(test_text)}\n"
            f"Получено: {repr(decoded)}"
        )

    print("Проверка успешно пройдена!")
    print(f"Количество тестовых токенов: {len(encoded)}")
    print("=== Подготовка завершена ===")


if __name__ == "__main__":
    prepare()
