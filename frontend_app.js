
const API_URL = "http://localhost:10000";

const messages = document.getElementById("messages");
const form = document.getElementById("message-form");
const input = document.getElementById("message-input");
const newChatButton = document.getElementById("new-chat");

function addMessage(text, type) {
    const message = document.createElement("div");

    message.className = `message ${type}`;
    message.textContent = text;

    messages.appendChild(message);
    messages.scrollTop = messages.scrollHeight;
}

async function sendMessage(text) {
    addMessage(text, "user");

    input.value = "";

    try {
        const response = await fetch(`${API_URL}/api/chat`, {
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
            throw new Error(data.error || "Ошибка сервера");
        }

        addMessage(data.reply, "assistant");

    } catch (error) {
        addMessage(
            "Не удалось связаться с сервером.",
            "assistant"
        );

        console.error(error);
    }
}

form.addEventListener("submit", (event) => {
    event.preventDefault();

    const text = input.value.trim();

    if (text) {
        sendMessage(text);
    }
});

newChatButton.addEventListener("click", () => {
    messages.innerHTML = "";

    addMessage(
        "Привет! Я Лара. Чем займёмся?",
        "assistant"
    );
});
