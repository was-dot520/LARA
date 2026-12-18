
import uuid
from datetime import datetime, timezone


chats = {}


def create_chat(user_id="default"):
    chat_id = str(uuid.uuid4())

    chats[chat_id] = {
        "id": chat_id,
        "user_id": str(user_id),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "messages": []
    }

    return chat_id


def add_message(chat_id, role, content):
    if chat_id not in chats:
        return False

    if role not in ("user", "assistant"):
        return False

    if not isinstance(content, str) or not content.strip():
        return False

    chats[chat_id]["messages"].append({
        "role": role,
        "content": content.strip(),
        "time": datetime.now(timezone.utc).isoformat()
    })

    return True


def get_chat(chat_id):
    return chats.get(chat_id)


def get_all_chats(user_id="default"):
    return [
        chat for chat in chats.values()
        if chat["user_id"] == str(user_id)
    ]


def delete_chat(chat_id, user_id="default"):
    chat = chats.get(chat_id)

    if chat is None:
        return False

    if chat["user_id"] != str(user_id):
        return False

    del chats[chat_id]
    return True
