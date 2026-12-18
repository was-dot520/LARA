
import torch
from torch.utils.data import Dataset, DataLoader

from ai_model import LaraModel
from ai_tokenizer import LaraTokenizer


class TextDataset(Dataset):
    def __init__(self, texts, tokenizer, seq_len=256):
        self.data = []

        for text in texts:
            tokens = tokenizer.encode(text)

            for i in range(0, len(tokens) - seq_len, seq_len):
                chunk = tokens[i:i + seq_len + 1]

                if len(chunk) == seq_len + 1:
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
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = LaraTokenizer()
    tokenizer.load("lara_tokenizer.json")

    with open("training.txt", "r", encoding="utf-8") as file:
        texts = [file.read()]

    dataset = TextDataset(texts, tokenizer)

    if len(dataset) == 0:
        raise ValueError(
            "Недостаточно текста для обучения. "
            "Нужно минимум 257 токенов."
        )

    loader = DataLoader(
        dataset,
        batch_size=8,
        shuffle=True
    )

    model = LaraModel().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003
    )

    loss_function = torch.nn.CrossEntropyLoss()

    model.train()

    for epoch in range(10):
        total_loss = 0

        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)

            loss = loss_function(
                outputs.reshape(-1, outputs.size(-1)),
                targets.reshape(-1)
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / len(loader)

        print(
            f"Эпоха {epoch + 1}: "
            f"ошибка {average_loss:.4f}"
        )

    torch.save(
        model.state_dict(),
        "lara_model.pth"
    )


if __name__ == "__main__":
    train()
