
import torch

from ai_model import LaraModel
from ai_tokenizer import LaraTokenizer


MODEL_FILE = "lara_model.pth"
TOKENIZER_FILE = "lara_tokenizer.json"

MAX_CONTEXT_TOKENS = 96
MAX_GENERATION_TOKENS = 20


def load_model(device):
    # Уменьшаем нагрузку на процессор Render.
    torch.set_num_threads(1)

    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    print("Загружаю токенизатор...")

    tokenizer = LaraTokenizer()
    tokenizer.load(TOKENIZER_FILE)

    print("Загружаю нейросеть...")

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=device,
        weights_only=True
    )

    model = LaraModel(
        vocab_size=checkpoint["vocab_size"],
        d_model=checkpoint["d_model"],
        n_heads=checkpoint["n_heads"],
        n_layers=checkpoint["n_layers"],
        max_seq_len=checkpoint["max_seq_len"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    print("LARA готова к диалогу!")

    return model, tokenizer


def generate(
    model,
    tokenizer,
    prompt,
    max_new_tokens=50
):
    device = next(model.parameters()).device

    tokens = tokenizer.encode(prompt)

    if not tokens:
        raise ValueError("Начальный текст пустой")

    # Ограничиваем количество новых токенов.
    max_new_tokens = max(
        1,
        min(
            int(max_new_tokens),
            MAX_GENERATION_TOKENS
        )
    )

    # Оставляем место для генерации.
    context_limit = min(
        MAX_CONTEXT_TOKENS,
        model.max_seq_len - max_new_tokens
    )

    context_limit = max(1, context_limit)

    # Берём только последние токены контекста.
    tokens = tokens[-context_limit:]

    input_ids = torch.tensor(
        [tokens],
        dtype=torch.long,
        device=device
    )

    with torch.inference_mode():
        for _ in range(max_new_tokens):

            logits = model(input_ids)

            next_token_logits = logits[:, -1, :]

            next_token = torch.argmax(
                next_token_logits,
                dim=-1
            ).unsqueeze(1)

            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

    return tokenizer.decode(
        input_ids[0].tolist()
    )


def main():
    print("=== LARA GENERATOR ===")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model, tokenizer = load_model(device)

    print("Лара готова!")
    print("Устройство:", device)

    prompt = input("Ты: ")

    response = generate(
        model,
        tokenizer,
        prompt
    )

    print("\nЛара:", response)
    print("=== GENERATION COMPLETE ===")


if __name__ == "__main__":
    main()
