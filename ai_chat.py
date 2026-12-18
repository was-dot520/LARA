
import torch

from ai_generate import load_model, generate


MAX_HISTORY_MESSAGES = 6


class LaraChat:
    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print("Запускаю LARA...")

        self.model, self.tokenizer = load_model(
            self.device
        )

        self.history = []

        print("LARA готова к диалогу!")

    def build_context(self, message):
        conversation = []

        for user_message, assistant_message in self.history:
            conversation.append(
                f"Пользователь: {user_message}"
            )
            conversation.append(
                f"Лара: {assistant_message}"
            )

        conversation.append(
            f"Пользователь: {message}"
        )

        conversation.append("Лара:")

        return "\n".join(conversation)

    def send_message(self, message):
        message = message.strip()

        if not message:
            return "Напиши что-нибудь!"

        context = self.build_context(message)

        response = generate(
            self.model,
            self.tokenizer,
            context,
            max_new_tokens=50
        )

        if response.startswith(context):
            response = response[len(context):]

        response = response.strip()

        if not response:
            response = "Пока не получилось сформировать ответ."

        self.history.append(
            (message, response)
        )

        self.history = self.history[
            -MAX_HISTORY_MESSAGES:
        ]

        return response


def main():
    chat = LaraChat()

    print("\n=== LARA CHAT ===")
    print("Для выхода напиши: выход\n")

    while True:
        message = input("Ты: ")

        if message.lower().strip() in [
            "выход",
            "exit",
            "quit"
        ]:
            print("Диалог завершён.")
            break

        response = chat.send_message(message)

        print("\nЛара:", response)
        print()


if __name__ == "__main__":
    main()
