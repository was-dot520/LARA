
import uuid
from datetime import datetime


chats = {}


def create_chat():
    chat_id = str(uuid.uuid4())

    chats[chat_id] = {
        "id": chat_id,
        "created_at": datetime.now().isoformat(),
        "messages": []
    }

    return chat_id


def add_message(chat_id, role, content):
    if chat_id not in chats:
        return False

    chats[chat_id]["messages"].append({
        "role": role,
        "content": content,
        "time": datetime.now().isoformat()
    })

    return True


def get_chat(chat_id):
    return chats.get(chat_id)


def get_all_chats():
    return list(chats.values())


def delete_chat(chat_id):
    if chat_id not in chats:
        return False

    del chats[chat_id]
    return True
