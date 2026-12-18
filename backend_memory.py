
import json
import os


MEMORY_FILE = "lara_memory.json"


def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return {}

    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, dict) else {}

    except (json.JSONDecodeError, OSError):
        return {}


def save_memory(memory):
    temporary_file = MEMORY_FILE + ".tmp"

    with open(temporary_file, "w", encoding="utf-8") as file:
        json.dump(
            memory,
            file,
            ensure_ascii=False,
            indent=4
        )

    os.replace(temporary_file, MEMORY_FILE)


def remember(user_id, key, value):
    if not isinstance(key, str) or not key.strip():
        return False

    memory = load_memory()
    user_id = str(user_id)

    if user_id not in memory:
        memory[user_id] = {}

    memory[user_id][key] = value

    save_memory(memory)
    return True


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
