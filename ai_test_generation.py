
import torch

from ai_generate import load_model, generate


def test_generation():
    print("=== LARA GENERATION TEST ===")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Загружаю LARA...")

    model, tokenizer = load_model(device)

    print("Проверяю генерацию...")

    prompt = "Привет!"

    result = generate(
        model,
        tokenizer,
        prompt,
        max_new_tokens=10
    )

    print("Начальный текст:", prompt)
    print("Результат:", result)

    if not isinstance(result, str) or not result.strip():
        raise RuntimeError(
            "LARA не смогла сгенерировать текст"
        )

    print("Проверка генерации пройдена!")
    print("=== TEST COMPLETE ===")


if __name__ == "__main__":
    test_generation()
