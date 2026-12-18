
from ai_tokenizer import LaraTokenizer


def prepare():
    print("Начинаю подготовку Лары...")

    tokenizer = LaraTokenizer()

    print("Обучаю токенизатор...")

    tokenizer.train(["training.txt"])

    print("Сохраняю токенизатор...")

    tokenizer.save("lara_tokenizer.json")

    print("Подготовка завершена!")


if __name__ == "__main__":
    prepare()
