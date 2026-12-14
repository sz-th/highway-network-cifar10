import os
import urllib.request
import torch
from torch.utils.data import Dataset


TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


class CharTokenizer:
    def __init__(self, text):
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}

    def encode(self, s):
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(self.itos[i] for i in ids)

    def state_dict(self):
        return {
            "vocab_size": self.vocab_size,
            "stoi": self.stoi,
            "itos": self.itos,
        }

    @classmethod
    def from_state_dict(cls, state):
        obj = cls.__new__(cls)
        obj.vocab_size = state["vocab_size"]
        obj.stoi = state["stoi"]
        obj.itos = {int(k): v for k, v in state["itos"].items()}
        return obj


class TinyShakespeareDataset(Dataset):
    def __init__(self, data_tensor, block_size):
        self.data = data_tensor
        self.block_size = block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + 1 + self.block_size]
        return x, y


def download_tiny_shakespeare(data_dir="./data"):
    os.makedirs(data_dir, exist_ok=True)
    file_path = os.path.join(data_dir, "input.txt")
    if not os.path.exists(file_path):
        urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, file_path)
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return text, file_path


def load_tiny_shakespeare(data_dir="./data", train_split=0.9):
    text, file_path = download_tiny_shakespeare(data_dir)
    tokenizer = CharTokenizer(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    n = int(train_split * len(data))
    train_data = data[:n]
    val_data = data[n:]
    return train_data, val_data, tokenizer, file_path


def get_batch(data_tensor, block_size, batch_size, device):
    ix = torch.randint(len(data_tensor) - block_size, (batch_size,))
    x = torch.stack([data_tensor[i : i + block_size] for i in ix])
    y = torch.stack([data_tensor[i + 1 : i + 1 + block_size] for i in ix])
    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y
