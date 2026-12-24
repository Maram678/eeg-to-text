"""Train the EEG encoder (and optionally the language model) and keep the best checkpoint."""

import argparse
from pathlib import Path

import torch

from eeg2text.data import make_loader, require_cache
from eeg2text.model import build_model, load_language_model, save_checkpoint
from eeg2text.utils import get_device, load_config, save_json, set_seed


def trainable_parameters(model):
    """Split the trainable parameters into (everything outside the LM, the LM)."""
    lm_ids = {id(parameter) for parameter in model.lm.parameters()}
    encoder = [p for p in model.parameters() if p.requires_grad and id(p) not in lm_ids]
    lm = [p for p in model.lm.parameters() if p.requires_grad]
    return encoder, lm


def build_optimizer(model, train_cfg):
    """AdamW with one learning rate for the EEG encoder and one for the language model.

    Every trainable parameter is included; a frozen language model gets no parameter group.
    """
    encoder, lm = trainable_parameters(model)
    groups = [{"params": encoder, "lr": train_cfg["encoder_lr"]}]
    if lm:
        groups.append({"params": lm, "lr": train_cfg["lm_lr"]})
    return torch.optim.AdamW(groups)


def run_epoch(model, loader, device, optimizer=None, grad_clip=None):
    """Run one pass over a loader and return the mean loss per sentence.

    With an optimizer the model is trained; without one it is only evaluated.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, total_sentences = 0.0, 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            features = batch["features"].to(device)
            mask = batch["mask"].to(device)
            labels = batch["labels"].to(device)
            loss = model(features, mask, labels).loss
            if training:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip:
                    parameters = [p for group in optimizer.param_groups for p in group["params"]]
                    torch.nn.utils.clip_grad_norm_(parameters, max_norm=grad_clip)
                optimizer.step()
            total_loss += loss.item() * features.size(0)
            total_sentences += features.size(0)
    return total_loss / total_sentences


def train(config, lm=None, tokenizer=None):
    """Train with the given configuration and return the per-epoch history.

    Writes `best.pt` (lowest dev loss), `last.pt` and `history.json` to `train.output_dir`.
    `lm` and `tokenizer` can be passed in; otherwise they are loaded by `model.lm_name`.
    """
    set_seed(config["seed"])
    device = get_device()
    train_cfg = config["train"]
    # Fail before downloading a language model if the data has not been prepared.
    require_cache(config["data"]["cache_dir"])
    if lm is None:
        lm, tokenizer = load_language_model(config["model"]["lm_name"])

    train_loader = make_loader(config, "train", tokenizer, train_cfg["batch_size"], shuffle=True)
    dev_loader = make_loader(config, "dev", tokenizer, train_cfg["batch_size"])
    norm_mean, norm_std = train_loader.dataset.mean, train_loader.dataset.std

    model = build_model(config, lm).to(device)
    optimizer = build_optimizer(model, train_cfg)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=train_cfg["lr_step_size"], gamma=train_cfg["lr_gamma"]
    )
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    history = []
    best_dev_loss = float("inf")
    for epoch in range(1, train_cfg["epochs"] + 1):
        encoder_lr = optimizer.param_groups[0]["lr"]
        train_loss = run_epoch(model, train_loader, device, optimizer, train_cfg["grad_clip"])
        dev_loss = run_epoch(model, dev_loader, device)
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "dev_loss": dev_loss,
                "encoder_lr": encoder_lr,
            }
        )
        print(
            f"epoch {epoch}/{train_cfg['epochs']}  train loss {train_loss:.4f}  "
            f"dev loss {dev_loss:.4f}  encoder lr {encoder_lr:.2e}"
        )
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            save_checkpoint(
                output_dir / "best.pt", model, config, epoch, dev_loss, norm_mean, norm_std
            )
            print("  saved best checkpoint")
        save_json(output_dir / "history.json", {"history": history})
    save_checkpoint(
        output_dir / "last.pt", model, config, train_cfg["epochs"], dev_loss, norm_mean, norm_std
    )
    return history


def main():
    parser = argparse.ArgumentParser(description="Train the EEG-to-text model")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
