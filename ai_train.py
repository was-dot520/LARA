
import os
import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader

from ai_model import LaraModel
from ai_tokenizer import LaraTokenizer


TRAINING_FILE = "training.txt"
TOKENIZER_FILE = "lara_tokenizer.json"
MODEL_FILE = "lara_model.pth"

SEQ_LEN = 256
BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 0.0003


class TextDataset(Dataset):
    def __init__(self, tokens, seq_len=256):
        self.data = []
        self.seq_len = seq_len

        if len(tokens) < 2:
            raise ValueError("Недостаточно токенов")

        if len(tokens) <= seq_len:
            self.seq_len = len(tokens) - 1

        for i in range(
            0,
            len(tokens) - self.seq_len,
            self.seq_len
        ):
            chunk = tokens[i:i + self.seq_len + 1]

            if len(chunk) == self.seq_len + 1:
                self.data.append(chunk)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        chunk = torch.tensor(
            self.data[index],
            dtype=torch.long
        )

        return chunk[:-1], chunk[1:]


def train():
    print("=== LARA TRAINING ===")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Устройство:", device)

    if not os.path.exists(TRAINING_FILE):
        raise FileNotFoundError(TRAINING_FILE)

    if not os.path.exists(TOKENIZER_FILE):
        raise FileNotFoundError(TOKENIZER_FILE)

    tokenizer = LaraTokenizer()
    tokenizer.load(TOKENIZER_FILE)

    vocab_size = tokenizer.tokenizer.get_vocab_size()

    print("Размер словаря:", vocab_size)

    with open(
        TRAINING_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        text = file.read()

    tokens = tokenizer.encode(text)

    print("Количество токенов:", len(tokens))

    dataset = TextDataset(tokens, SEQ_LEN)

    if len(dataset) == 0:
        raise ValueError(
            "Недостаточно данных для обучения"
        )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    model = LaraModel(
        vocab_size=vocab_size,
        max_seq_len=SEQ_LEN
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    loss_function = nn.CrossEntropyLoss()

    model.train()

    for epoch in range(EPOCHS):
        total_loss = 0

        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = loss_function(
                outputs.reshape(-1, vocab_size),
                targets.reshape(-1)
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                1.0
            )

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        print(
            f"Эпоха {epoch + 1}/{EPOCHS} | "
            f"Ошибка: {average_loss:.4f}"
        )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": vocab_size,
            "d_model": 256,
            "n_heads": 8,
            "n_layers": 6,
            "max_seq_len": SEQ_LEN
        },
        MODEL_FILE
    )

    print("Модель сохранена!")
    print("=== ОБУЧЕНИЕ ЗАВЕРШЕНО ===")


if __name__ == "__main__":
    train()
