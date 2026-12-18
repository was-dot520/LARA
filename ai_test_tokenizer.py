
from ai_tokenizer import LaraTokenizer


def test_tokenizer():
    tokenizer = LaraTokenizer()
    tokenizer.load("lara_tokenizer.json")

    examples = [
        "Привет! Я Лара.",
        "Я изучаю русский язык.",
        "Космос очень интересен.",
        "Искусственный интеллект."
    ]

    for text in examples:
        tokens = tokenizer.encode(text)
        decoded = tokenizer.decode(tokens)

        if decoded != text:
            raise AssertionError(
                f"Ошибка восстановления: {text}"
            )

        print(f"Успешно: {text}")
        print(f"Количество токенов: {len(tokens)}")

    print("Все проверки пройдены!")


if __name__ == "__main__":
    test_tokenizer()
