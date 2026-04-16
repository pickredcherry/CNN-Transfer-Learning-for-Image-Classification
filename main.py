import argparse
import copy
import json
import os

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import make_grid


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


class ConvBlock(nn.Module):
    def __init__(self, input_channels, output_channels, pool=True):
        super().__init__()
        layers = [
            nn.Conv2d(input_channels, output_channels, 3, padding=1),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(2))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class MultiHeadCNN(nn.Module):
    def __init__(self, n1=10, n2=10):
        super().__init__()
        self.backbone = nn.Sequential(
            ConvBlock(1, 32, pool=True),
            ConvBlock(32, 64, pool=True),
            ConvBlock(64, 128, pool=False),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.heads = nn.ModuleList([self._make_head(n) for n in (n1, n2)])

    @staticmethod
    def _make_head(n):
        return nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, n),
        )

    def forward(self, x, head=1):
        return self.heads[head - 1](self.backbone(x))


def get_dataloaders(data_root, dataset_name, batch_size=128):
    ds_map = {
        "mnist": datasets.MNIST,
        "fashionmnist": datasets.FashionMNIST,
    }
    ds = ds_map[dataset_name.lower()]

    def loader(train):
        return DataLoader(
            ds(root=data_root, train=train, download=True, transform=transforms.ToTensor()),
            batch_size=batch_size,
            shuffle=train,
            num_workers=2,
            pin_memory=True,
        )

    return loader(True), loader(False)


def run_epoch(model, loader, criterion, device, head, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            logits = model(x, head=head)
            loss = criterion(logits, y)

            if train:
                loss.backward()
                optimizer.step()

        n = x.size(0)
        total_loss += loss.item() * n
        total_correct += (logits.argmax(1) == y).sum().item()
        total += n

    return total_loss / total, total_correct / total


def fit(model, train_loader, test_loader, criterion, optimizer, device, head, epochs, other=None, tag="task"):
    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": [],
    }
    if other is not None:
        history["other_test_loss"] = []
        history["other_test_acc"] = []

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, head, optimizer)
        te_loss, te_acc = run_epoch(model, test_loader, criterion, device, head)

        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)

        log = f"[{tag}] {epoch:02d}/{epochs} | train_acc={tr_acc:.4f} | test_acc={te_acc:.4f}"

        if other is not None:
            other_loader, other_head = other
            o_loss, o_acc = run_epoch(model, other_loader, criterion, device, other_head)
            history["other_test_loss"].append(o_loss)
            history["other_test_acc"].append(o_acc)
            log += f" | other_acc={o_acc:.4f}"

        print(log)

    return history


def set_backbone_trainable(model, flag):
    for p in model.backbone.parameters():
        p.requires_grad = flag


def freeze_first_n_blocks(model, n):
    blocks = [m for m in model.backbone if isinstance(m, ConvBlock)]
    for i, block in enumerate(blocks):
        for p in block.parameters():
            p.requires_grad = i >= n


def make_optimizer(model, lr, weight_decay=1e-4):
    params = [p for p in model.parameters() if p.requires_grad]
    return optim.Adam(params, lr=lr, weight_decay=weight_decay)


def save_state(model, path):
    torch.save(model.state_dict(), path)


def load_state(model, path, device):
    model.load_state_dict(torch.load(path, map_location=device))


def plot_history(history, path, title):
    fig, ax = plt.subplots(figsize=(10, 6))
    for k, v in history.items():
        if k != "epoch":
            ax.plot(history["epoch"], v, label=k)
    ax.set(xlabel="Epoch", ylabel="Value", title=title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_all_histories(all_histories, path):
    fig, ax = plt.subplots(figsize=(14, 8))
    for name, h in all_histories.items():
        ax.plot(h["epoch"], h["test_acc"], label=f"{name}:test_acc")
        if "other_test_acc" in h:
            ax.plot(h["epoch"], h["other_test_acc"], label=f"{name}:other_test_acc")
    ax.set(xlabel="Epoch", ylabel="Accuracy", title="All learning curves")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def collect_task2_predictions(model, loader, device):
    model.eval()
    xs, ys, probs = [], [], []

    for x, y in loader:
        logits = model(x.to(device), head=2)
        xs.append(x.cpu())
        ys.append(y.cpu())
        probs.append(torch.softmax(logits, dim=1).cpu())

    return {
        "images": torch.cat(xs, dim=0),
        "labels": torch.cat(ys, dim=0),
        "scores": torch.cat(probs, dim=0),
    }


@torch.no_grad()
def find_most_class_like_images(bundle):
    labels = bundle["labels"]
    scores = bundle["scores"]
    num_classes = scores.size(1)

    result = {}
    for c in range(num_classes):
        idx_c = torch.where(labels == c)[0]
        if idx_c.numel() == 0:
            continue

        result[str(c)] = {}
        for t in range(num_classes):
            best_local_idx = scores[idx_c, t].argmax()
            best_global_idx = idx_c[best_local_idx].item()
            result[str(c)][str(t)] = best_global_idx

    return result


def save_similarity_grids(bundle, index_map, out_dir):
    ensure_dir(out_dir)
    images = bundle["images"]

    for c_str, mapping in index_map.items():
        n = len(mapping)
        grid = make_grid(
            [images[mapping[str(t)]] for t in range(n)],
            nrow=n,
            normalize=True,
            value_range=(0, 1),
            padding=2,
        )
        fig, ax = plt.subplots(figsize=(2 * n, 2.5))
        ax.imshow(grid.permute(1, 2, 0).squeeze(), cmap="gray")
        ax.axis("off")
        ax.set_title(f"class c={c_str}")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"class_{c_str}.png"), dpi=150)
        plt.close(fig)


def main(args):
    ensure_dir(args.output_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.CrossEntropyLoss()
    out = args.output_dir

    mnist_train, mnist_test = get_dataloaders(args.data_root, "mnist", args.batch_size)
    task2_train, task2_test = get_dataloaders(args.data_root, args.second_dataset, args.batch_size)

    def run(tag, model, loader_tr, loader_te, lr, epochs, head=2, other=None):
        opt = make_optimizer(model, lr)
        hist = fit(
            model,
            loader_tr,
            loader_te,
            criterion,
            opt,
            device,
            head=head,
            epochs=epochs,
            other=other,
            tag=tag,
        )
        plot_history(hist, os.path.join(out, f"{tag}.png"), tag.replace("_", " ").title())
        return hist

    model = MultiHeadCNN().to(device)

    hist1 = run(
        "01_task1_mnist",
        model,
        mnist_train,
        mnist_test,
        args.lr_task1,
        args.epochs_task1,
        head=1,
    )

    save_path = os.path.join(out, "after_task1.pt")
    save_state(model, save_path)

    all_histories = {"01_task1_mnist": hist1}
    candidate_models = {}
    model_frozen = None

    def make_frozen():
        m = copy.deepcopy(model).to(device)
        set_backbone_trainable(m, False)
        return m, args.lr_head2_frozen, args.epochs_head2_frozen, None

    def make_unfrozen():
        if model_frozen is None:
            raise RuntimeError("Frozen model is not initialized yet")
        m = copy.deepcopy(model_frozen).to(device)
        set_backbone_trainable(m, True)
        return m, args.lr_joint_finetune, args.epochs_joint_finetune, (mnist_test, 1)

    def make_reload():
        m = MultiHeadCNN().to(device)
        load_state(m, save_path, device)
        return m, args.lr_reload_unfrozen, args.epochs_reload_unfrozen, (mnist_test, 1)

    def make_random():
        m = MultiHeadCNN().to(device)
        freeze_first_n_blocks(m, args.freeze_first_blocks)
        return m, args.lr_random_frozen, args.epochs_random_frozen, None

    experiments = [
        ("02_task2_frozen", make_frozen),
        ("03_task2_unfrozen", make_unfrozen),
        ("04_task2_reload_unfrozen", make_reload),
        ("05_task2_random_frozen", make_random),
    ]

    for tag, build in experiments:
        current_model, lr, epochs, other = build()
        hist = run(tag, current_model, task2_train, task2_test, lr, epochs, head=2, other=other)
        all_histories[tag] = hist
        candidate_models[tag] = (max(hist["test_acc"]), copy.deepcopy(current_model.state_dict()))

        if tag == "02_task2_frozen":
            model_frozen = current_model

    plot_all_histories(all_histories, os.path.join(out, "06_all_curves.png"))

    best_name, (best_acc, best_state) = max(candidate_models.items(), key=lambda x: x[1][0])
    best_model = MultiHeadCNN().to(device)
    best_model.load_state_dict(best_state)

    bundle = collect_task2_predictions(best_model, task2_test, device)
    index_map = find_most_class_like_images(bundle)
    save_similarity_grids(bundle, index_map, os.path.join(out, "similarity_grids"))
    save_json(index_map, os.path.join(out, "task2_class_similarity_indices.json"))

    save_json(
        {
            "best_model_for_task2": best_name,
            "best_task2_test_acc": best_acc,
            "second_dataset": args.second_dataset,
            "saved_state_after_task1": save_path,
            "freeze_first_blocks": args.freeze_first_blocks,
        },
        os.path.join(out, "summary.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add = parser.add_argument

    add("--data-root", type=str, default="./data")
    add("--output-dir", type=str, default="./runs_mnist_transfer")
    add("--second-dataset", type=str, default="FashionMNIST")
    add("--batch-size", type=int, default=128)
    add("--freeze-first-blocks", type=int, default=1)

    for tag, default in [
        ("task1", 1e-3),
        ("head2-frozen", 1e-3),
        ("finetune", 3e-4),
        ("reload-unfrozen", 3e-4),
        ("random-frozen", 1e-3),
    ]:
        add(f"--epochs-{tag}", type=int, default=5)
        add(f"--lr-{tag}", type=float, default=default)

    args = parser.parse_args()
    main(args)