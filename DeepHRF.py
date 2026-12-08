"""DeepHRF for grading tobacco leaves (A/B/C)."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
GRADES = "ABC"


class DeepHRF(nn.Module):
    def __init__(self):
        super().__init__()
        self.spectral = nn.Sequential(
            nn.Conv3d(1, 1, (3, 1, 1), padding=(1, 0, 0)), nn.Sigmoid()
        )
        self.hsi = nn.Sequential(
            nn.Conv3d(1, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv3d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.GELU()
        )
        self.skip = nn.Conv3d(1, 32, 1, stride=2)
        self.rgb = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GroupNorm(4, 32), nn.GELU()
        )
        self.spatial = nn.Sequential(nn.Conv2d(32, 1, 1), nn.Sigmoid())
        self.q = nn.Linear(32, 16)
        self.key = nn.Linear(32, 16)
        self.value = nn.Linear(32, 32)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.head = nn.Sequential(
            nn.Linear(64, 32), nn.GELU(), nn.Dropout(0.3), nn.Linear(32, 3)
        )

    def forward(self, hsi, rgb):
        hsi = hsi * (1 + self.spectral(hsi))
        h = (self.hsi(hsi) + self.skip(hsi)).mean(2)
        r = self.rgb(rgb)
        r = r * (1 + self.spatial(r))

        # Each HSI query attends to the 16 RGB regions.
        h = F.adaptive_avg_pool2d(h, 4).flatten(2).transpose(1, 2)
        r = F.adaptive_avg_pool2d(r, 4).flatten(2).transpose(1, 2)
        scores = self.q(h) @ self.key(r).transpose(1, 2) / 4
        h = h + self.gamma * (scores.softmax(-1) @ self.value(r))
        return self.head(torch.cat([h.mean(1), r.mean(1)], dim=1))


def load_data(path):
    with np.load(path, allow_pickle=False) as data:
        h = torch.from_numpy(data["hsi"]).permute(0, 3, 1, 2).contiguous().unsqueeze(1)
        r = torch.from_numpy(data["rgb"]).permute(0, 3, 1, 2).contiguous().float() / 255
        y = torch.from_numpy(data["label"]).long()
        return TensorDataset(h, r, y, torch.from_numpy(data["leaf"]))


def train(model, dataset, epochs, device):
    loader = DataLoader(dataset, batch_size=2, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.001)
    model.train()
    for epoch in range(epochs):
        total = 0.0
        for h, r, y, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(h.to(device), r.to(device))
            loss = F.cross_entropy(logits, y.to(device), label_smoothing=0.05)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(y)
        print(f"Epoch {epoch + 1}/{epochs}  loss = {total / len(dataset):.4f}")
    output = ROOT / "model" / "demo.npz"
    np.savez(output, **{k: v.cpu().numpy() for k, v in model.state_dict().items()})
    print("Saved model/demo.npz")


@torch.inference_mode()
def predict(model, dataset, device):
    model.eval()
    batches = [model(h.to(device), r.to(device)).softmax(1).cpu()
               for h, r, _, _ in DataLoader(dataset, batch_size=2)]
    probs = torch.cat(batches)
    labels, leaves = dataset.tensors[2:]
    print("Leaf  True  Pred     P(A)    P(B)    P(C)")
    correct = 0
    for leaf in leaves.unique():
        mask = leaves == leaf
        p = probs[mask].mean(0)
        pred = p.argmax().item()
        truth = labels[mask][0].item()
        correct += int(pred == truth)
        print(f"{leaf.item():04d}    {GRADES[truth]}     {GRADES[pred]}    "
              + "  ".join(f"{v:.4f}" for v in p))
    print(f"Correct leaves: {correct}/{len(leaves.unique())}")
    return probs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", choices=["train", "predict"], default="predict")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--weights", type=Path, default=ROOT / "model" / "DeepHRF.npz")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(42)
    model = DeepHRF().to(args.device)
    if args.mode == "train":
        train(model, load_data(ROOT / "data" / "train.npz"), args.epochs, args.device)
    else:
        with np.load(args.weights, allow_pickle=False) as weights:
            model.load_state_dict({k: torch.from_numpy(weights[k]) for k in weights.files})
        predict(model, load_data(ROOT / "data" / "test.npz"), args.device)


if __name__ == "__main__":
    main()
