
import platform
import sys


def check_environment():
    print("=== LARA ENVIRONMENT CHECK ===")

    print("Python:", sys.version)
    print("Platform:", platform.platform())
    print("Architecture:", platform.machine())

    try:
        import torch

        print("PyTorch:", torch.__version__)
        print("CUDA available:", torch.cuda.is_available())

        if torch.cuda.is_available():
            print("GPU:", torch.cuda.get_device_name(0))
        else:
            print("GPU не обнаружен. Будет использоваться CPU.")

    except ImportError:
        print("PyTorch не установлен.")

    try:
        import tokenizers

        print("Tokenizers:", tokenizers.__version__)

    except ImportError:
        print("Tokenizers не установлена.")

    print("=== CHECK COMPLETE ===")


if __name__ == "__main__":
    check_environment()
