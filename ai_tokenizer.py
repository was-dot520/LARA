
import json
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel


class LaraTokenizer:
    def __init__(self):
        self.tokenizer = Tokenizer(
            BPE(unk_token="[UNK]")
        )

        self.tokenizer.pre_tokenizer = ByteLevel()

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

    def encode(self, text):
        return self.tokenizer.encode(text).ids

    def decode(self, ids):
        return self.tokenizer.decode(ids)

    def save(self, path="lara_tokenizer.json"):
        self.tokenizer.save(path)

    def load(self, path="lara_tokenizer.json"):
        self.tokenizer = Tokenizer.from_file(path)
