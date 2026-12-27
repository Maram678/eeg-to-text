"""EEG encoder (per-word CNNs, adapters, Transformer) and its wrapper around a seq2seq LM."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn


class SinusoidalPositions(nn.Module):
    """Fixed sine and cosine position encodings."""

    def __init__(self, num_positions, dim):
        super().__init__()
        position = torch.arange(num_positions, dtype=torch.float).unsqueeze(1)
        frequency = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float) * (-math.log(10000.0) / dim)
        )
        table = torch.zeros(num_positions, dim)
        table[:, 0::2] = torch.sin(position * frequency)
        table[:, 1::2] = torch.cos(position * frequency[: dim // 2])
        self.register_buffer("table", table, persistent=False)

    def forward(self, x):
        """Return the encodings for the positions of `x` (batch, positions, dim)."""
        return self.table[: x.size(1)]


class WordCNN(nn.Module):
    """Two-layer CNN over one word's (bands, channels) grid.

    The eye-tracking measures (FFD, TRT, GD) are the input channels of the convolution.
    """

    def __init__(self, num_bands, num_channels, num_measures, conv_channels, output_dim):
        super().__init__()
        first, second = conv_channels
        self.input_norm = nn.BatchNorm2d(num_measures)
        self.conv1 = nn.Conv2d(num_measures, first, kernel_size=5, stride=1, padding=2)
        self.norm1 = nn.BatchNorm2d(first)
        self.conv2 = nn.Conv2d(first, second, kernel_size=5, stride=1, padding=2)
        self.norm2 = nn.BatchNorm2d(second)
        self.fc = nn.Linear(second * num_bands * num_channels, output_dim)

    def forward(self, x):
        """Map (batch, bands, channels, measures) to (batch, output_dim)."""
        x = self.input_norm(x.permute(0, 3, 1, 2))
        x = F.relu(self.norm1(self.conv1(x)))
        x = F.relu(self.norm2(self.conv2(x)))
        return self.fc(x.flatten(1))


class Adapter(nn.Module):
    """Linear layer, GELU and LayerNorm that lift a CNN feature to the Transformer width."""

    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)
        # Small initial weights, as in the notebooks, for a stable start.
        nn.init.xavier_normal_(self.fc.weight, gain=1e-2)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        return self.norm(F.gelu(self.fc(x)))


class EEGEncoder(nn.Module):
    """Encode a padded sequence of word-level EEG features as language-model input embeddings.

    Every word position has its own CNN and adapter. The adapted features get sinusoidal
    positions and a LayerNorm, pass through a Transformer encoder that ignores padded positions,
    and are projected to `output_dim`, the hidden size of the language model.
    """

    def __init__(
        self,
        output_dim,
        max_words=50,
        num_bands=8,
        num_channels=105,
        num_measures=3,
        conv_channels=(16, 32),
        cnn_output_dim=64,
        transformer_dim=1024,
        num_heads=8,
        num_layers=4,
        dropout=0.2,
        projection=True,
    ):
        super().__init__()
        if not projection and transformer_dim != output_dim:
            raise ValueError(
                f"Without a projection, transformer_dim ({transformer_dim}) must equal the "
                f"language model's hidden size ({output_dim})."
            )
        self.max_words = max_words
        self.output_dim = output_dim
        self.cnns = nn.ModuleList(
            WordCNN(num_bands, num_channels, num_measures, conv_channels, cnn_output_dim)
            for _ in range(max_words)
        )
        self.adapters = nn.ModuleList(
            Adapter(cnn_output_dim, transformer_dim) for _ in range(max_words)
        )
        self.positions = SinusoidalPositions(max_words, transformer_dim)
        self.input_norm = nn.LayerNorm(transformer_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim, nhead=num_heads, dropout=dropout, batch_first=True
        )
        # The nested-tensor fast path only changes inference speed. It is off so that training and
        # evaluation run the same code.
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        if projection:
            self.projection = nn.Sequential(
                nn.Linear(transformer_dim, output_dim), nn.GELU(), nn.LayerNorm(output_dim)
            )
        else:
            self.projection = nn.Identity()

    def forward(self, features, mask):
        """Map (batch, max_words, bands, channels, measures) to (batch, max_words, output_dim).

        `mask` is 1 for real words and 0 for padding.
        """
        if features.size(1) != self.max_words:
            raise ValueError(f"expected {self.max_words} word positions, got {features.size(1)}")
        words = [self.adapters[i](self.cnns[i](features[:, i])) for i in range(self.max_words)]
        x = torch.stack(words, dim=1)
        x = self.input_norm(x + self.positions(x))
        x = self.transformer(x, src_key_padding_mask=mask == 0)
        return self.projection(x)


class EEGToText(nn.Module):
    """EEG encoder followed by a pretrained sequence-to-sequence language model.

    The encoder output replaces the token embeddings of the language model's own encoder
    (`inputs_embeds`). `lm` is a Hugging Face BART or T5 conditional-generation model, or any
    module with the same `forward(inputs_embeds, attention_mask, labels)` and `generate` calls.
    """

    def __init__(self, lm, encoder, freeze_lm=True):
        super().__init__()
        self.lm = lm
        self.encoder = encoder
        self.freeze_lm = freeze_lm
        if freeze_lm:
            for parameter in self.lm.parameters():
                parameter.requires_grad = False

    def forward(self, features, mask, labels):
        """Teacher-forced pass: returns the language model output with `loss` and `logits`."""
        embeddings = self.encoder(features, mask)
        return self.lm(inputs_embeds=embeddings, attention_mask=mask, labels=labels)

    @torch.no_grad()
    def generate(self, features, mask, **generation_kwargs):
        """Generate token ids from EEG features alone, without access to the target sentence."""
        embeddings = self.encoder(features, mask)
        return self.lm.generate(inputs_embeds=embeddings, attention_mask=mask, **generation_kwargs)


def lm_hidden_size(lm):
    """Width of the language model's input embeddings."""
    config = getattr(lm, "config", None)
    for name in ("d_model", "hidden_size"):
        if config is not None and getattr(config, name, None):
            return getattr(config, name)
    return lm.get_input_embeddings().embedding_dim


def load_language_model(name):
    """Load a pretrained seq2seq model and its tokenizer by Hugging Face name."""
    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as error:
        raise ImportError(
            "The transformers package is needed to load the language model: "
            "pip install transformers sentencepiece"
        ) from error
    # Recent transformers versions keep the dtype stored with the checkpoint (half precision for
    # facebook/bart-large), while the EEG encoder is float32, so the model is cast to float32.
    lm = AutoModelForSeq2SeqLM.from_pretrained(name).float()
    return lm, AutoTokenizer.from_pretrained(name)


def build_model(config, lm):
    """Create the EEG-to-text model for a configuration around a loaded language model."""
    data_cfg, model_cfg = config["data"], config["model"]
    encoder = EEGEncoder(
        output_dim=lm_hidden_size(lm),
        max_words=data_cfg["max_words"],
        num_bands=len(data_cfg["bands"]),
        num_channels=data_cfg["num_channels"],
        num_measures=len(data_cfg["eye_tracking_features"]),
        conv_channels=tuple(model_cfg["conv_channels"]),
        cnn_output_dim=model_cfg["cnn_output_dim"],
        transformer_dim=model_cfg["transformer_dim"],
        num_heads=model_cfg["num_heads"],
        num_layers=model_cfg["num_layers"],
        dropout=model_cfg["dropout"],
        projection=model_cfg["projection"],
    )
    return EEGToText(lm, encoder, freeze_lm=model_cfg["freeze_lm"])


def save_checkpoint(path, model, config, epoch, dev_loss, norm_mean, norm_std):
    """Save what is needed to rebuild the model and to check that evaluation uses the same data.

    The language model's weights are stored only when it was fine-tuned; a frozen one is
    reloaded from its pretrained name.
    """
    torch.save(
        {
            "encoder": model.encoder.state_dict(),
            "lm": None if model.freeze_lm else model.lm.state_dict(),
            "config": config,
            "epoch": epoch,
            "dev_loss": dev_loss,
            "norm_mean": norm_mean,
            "norm_std": norm_std,
        },
        path,
    )


def load_checkpoint(path, device, lm=None, tokenizer=None):
    """Rebuild a trained model. Returns (model, tokenizer, checkpoint dictionary).

    `lm` and `tokenizer` can be passed in to avoid loading them by name.
    """
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. Train a model first with `python -m eeg2text.train`."
        )
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if lm is None:
        lm, tokenizer = load_language_model(checkpoint["config"]["model"]["lm_name"])
    model = build_model(checkpoint["config"], lm)
    model.encoder.load_state_dict(checkpoint["encoder"])
    if checkpoint["lm"] is not None:
        model.lm.load_state_dict(checkpoint["lm"])
    return model.to(device).eval(), tokenizer, checkpoint
