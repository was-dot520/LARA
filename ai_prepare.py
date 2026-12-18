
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

    file_size = os.path.getsize(TRAINING_FILE)

    if file_size == 0:
        raise ValueError(
            "Файл с обучающими данными пустой"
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

    print(f"Размер текста: {file_size} байт")
    print("Создаю токенизатор...")

    tokenizer = LaraTokenizer()

    print("Обучаю токенизатор...")

    tokenizer.train([TRAINING_FILE])

    print("Сохраняю токенизатор...")

    tokenizer.save(TOKENIZER_FILE)

    print("Проверяю сохранённый токенизатор...")

    test_text = "Привет! Я Лара."
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)

    if decoded != test_text:
        raise RuntimeError(
            "Проверка токенизатора не пройдена"
        )

    print("Проверка успешно пройдена!")
    print(f"Количество тестовых токенов: {len(encoded)}")
    print("=== Подготовка завершена ===")


if __name__ == "__main__":
    prepare()
