
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


class LaraTokenizer:
    def __init__(self):
        self.tokenizer = Tokenizer(
            BPE(unk_token="[UNK]")
        )

        self.tokenizer.pre_tokenizer = ByteLevel(
            add_prefix_space=False
        )

        self.tokenizer.decoder = ByteLevelDecoder()

        self.is_trained = False

    def train(self, files):
        trainer = BpeTrainer(
            vocab_size=8000,
            special_tokens=[
                "[UNK]",
                "[PAD]",
                "[BOS]",
                "[EOS]"
            ]
        )

        self.tokenizer.train(files, trainer)
        self.is_trained = True

    def encode(self, text):
        if not self.is_trained:
            raise RuntimeError(
                "Токенизатор ещё не обучен"
            )

        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        if not self.is_trained:
            raise RuntimeError(
                "Токенизатор ещё не обучен"
            )

        return self.tokenizer.decode(ids)

    def save(self, path="lara_tokenizer.json"):
        self.tokenizer.save(path)

    def load(self, path="lara_tokenizer.json"):
        self.tokenizer = Tokenizer.from_file(path)
        self.is_trained = True
