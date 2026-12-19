
const messages = document.getElementById("messages");
const form = document.getElementById("message-form");
const input = document.getElementById("message-input");
const newChatButton = document.getElementById("new-chat");

let isSending = false;

function addMessage(text, type) {
    const message = document.createElement("div");

    message.className = `message ${type}`;
    message.textContent = text;

    messages.appendChild(message);
    messages.scrollTop = messages.scrollHeight;
}

async function sendMessage(text) {
    if (isSending) return;

    isSending = true;
    input.disabled = true;

    addMessage(text, "user");

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                message: text
            })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.error || "Ошибка сервера"
            );
        }

        addMessage(
            data.response,
            "assistant"
        );

    } catch (error) {
        addMessage(
            "Не удалось связаться с LARA. Попробуйте позже.",
            "assistant"
        );

        console.error(error);

    } finally {
        isSending = false;
        input.disabled = false;
        input.focus();
    }
}

form.addEventListener("submit", (event) => {
    event.preventDefault();

    const text = input.value.trim();

    if (text && !isSending) {
        input.value = "";
        sendMessage(text);
    }
});

newChatButton.addEventListener("click", () => {
    if (isSending) return;

    messages.innerHTML = "";

    addMessage(
        "Привет! Я Лара. Чем займёмся?",
        "assistant"
    );
});
