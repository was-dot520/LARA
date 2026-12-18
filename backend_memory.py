
import json
import os


MEMORY_FILE = "lara_memory.json"


def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return {}

    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return {}


def save_memory(memory):
    with open(MEMORY_FILE, "w", encoding="utf-8") as file:
        json.dump(
            memory,
            file,
            ensure_ascii=False,
            indent=4
        )


def remember(user_id, key, value):
    memory = load_memory()

    user_id = str(user_id)

    if user_id not in memory:
        memory[user_id] = {}

    memory[user_id][key] = value

    save_memory(memory)


def recall(user_id):
    memory = load_memory()
    return memory.get(str(user_id), {})


def forget(user_id, key):
    memory = load_memory()
    user_id = str(user_id)

    if user_id in memory and key in memory[user_id]:
        del memory[user_id][key]
        save_memory(memory)
        return True

    return False
