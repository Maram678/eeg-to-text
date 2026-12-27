"""Train the EEG encoder (and optionally the language model) and keep the best checkpoint."""

import argparse
import time
from pathlib import Path

import torch

from eeg2text.data import make_loader, require_cache
from eeg2text.model import build_model, load_language_model, save_checkpoint
from eeg2text.utils import get_device, load_config, save_json, set_seed

RESUME_FILE = "resume.pt"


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


def run_epoch(model, loader, device, optimizer=None, grad_clip=None, max_batches=None, log_every=0):
    """Run one pass over a loader and return the mean loss per sentence.

    With an optimizer the model is trained; without one it is only evaluated. `max_batches`
    stops early (for quick checks on real data); `log_every` prints progress every N batches.
    """
    training = optimizer is not None
    model.train(training)
    total_loss, total_sentences = 0.0, 0
    start = time.time()
    with torch.set_grad_enabled(training):
        for step, batch in enumerate(loader, start=1):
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
            if log_every and step % log_every == 0:
                print(
                    f"  {'train' if training else 'dev'} batch {step}/{len(loader)}  "
                    f"loss {total_loss / total_sentences:.4f}  {time.time() - start:.0f}s",
                    flush=True,
                )
            if max_batches and step >= max_batches:
                break
    return total_loss / total_sentences


def _save_resume_state(path, model, optimizer, scheduler, epoch, history, best_dev_loss):
    """Everything needed to continue training after an interruption.

    Only trainable weights are stored: the encoder, and the language model when it is fine-tuned.
    """
    torch.save(
        {
            "encoder": model.encoder.state_dict(),
            "lm": None if model.freeze_lm else model.lm.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "history": history,
            "best_dev_loss": best_dev_loss,
            "rng_state": torch.get_rng_state(),
        },
        path,
    )


def train(config, lm=None, tokenizer=None, resume=False):
    """Train with the given configuration and return the per-epoch history.

    Writes `best.pt` (lowest dev loss), `last.pt` and `history.json` to `train.output_dir`.
    After every epoch the training state is also written to `resume.pt`, which is removed when
    training finishes. With `resume=True` training continues from that file if it exists.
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
    resume_path = output_dir / RESUME_FILE
    max_batches = train_cfg.get("max_batches")
    log_every = train_cfg.get("log_every", 0)

    history = []
    best_dev_loss = float("inf")
    first_epoch = 1
    if resume and resume_path.is_file():
        state = torch.load(resume_path, map_location=device, weights_only=True)
        model.encoder.load_state_dict(state["encoder"])
        if state["lm"] is not None:
            model.lm.load_state_dict(state["lm"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["rng_state"].cpu())
        history, best_dev_loss = state["history"], state["best_dev_loss"]
        first_epoch = state["epoch"] + 1
        print(f"resumed after epoch {state['epoch']} (best dev loss {best_dev_loss:.4f})")

    dev_loss = history[-1]["dev_loss"] if history else float("nan")
    for epoch in range(first_epoch, train_cfg["epochs"] + 1):
        encoder_lr = optimizer.param_groups[0]["lr"]
        start = time.time()
        train_loss = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            train_cfg["grad_clip"],
            max_batches=max_batches,
            log_every=log_every,
        )
        dev_loss = run_epoch(model, dev_loader, device, max_batches=max_batches)
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "dev_loss": dev_loss,
                "encoder_lr": encoder_lr,
                "seconds": round(time.time() - start, 1),
            }
        )
        print(
            f"epoch {epoch}/{train_cfg['epochs']}  train loss {train_loss:.4f}  "
            f"dev loss {dev_loss:.4f}  encoder lr {encoder_lr:.2e}  "
            f"{history[-1]['seconds']:.0f}s",
            flush=True,
        )
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            save_checkpoint(
                output_dir / "best.pt", model, config, epoch, dev_loss, norm_mean, norm_std
            )
            print("  saved best checkpoint")
        save_json(output_dir / "history.json", {"history": history})
        _save_resume_state(resume_path, model, optimizer, scheduler, epoch, history, best_dev_loss)
    save_checkpoint(
        output_dir / "last.pt", model, config, train_cfg["epochs"], dev_loss, norm_mean, norm_std
    )
    resume_path.unlink(missing_ok=True)
    return history


def main():
    parser = argparse.ArgumentParser(description="Train the EEG-to-text model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="continue from resume.pt in the output folder if an earlier run was interrupted",
    )
    args = parser.parse_args()
    train(load_config(args.config), resume=args.resume)


if __name__ == "__main__":
    main()
