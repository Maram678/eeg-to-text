"""The cleaned notebook is valid, has no outputs, and its cells run on synthetic data."""

import re
from pathlib import Path

import pytest
import torch
from fakes import FakeSeq2Seq

import eeg2text.model as model_module
import eeg2text.utils as utils_module

nbformat = pytest.importorskip("nbformat")

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "eeg_to_text.ipynb"


def read_notebook():
    return nbformat.read(NOTEBOOK, as_version=4)


def test_notebook_is_valid_and_clean():
    notebook = read_notebook()
    nbformat.validate(notebook)
    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert code_cells
    for cell in code_cells:
        assert cell.outputs == []
        assert cell.execution_count is None
    text = "\n".join(cell.source for cell in notebook.cells)
    assert not re.search(r"[\u0600-\u06FF]", text)
    assert "kaggle" not in text.lower()


def test_notebook_cells_run_on_synthetic_data(config, tokenizer, monkeypatch):
    """Execute every code cell with a tiny configuration and a stand-in language model."""
    # A non-interactive backend and a silent `show`, so the loss plot never opens a window.
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot

    monkeypatch.setattr(pyplot, "show", lambda *args, **kwargs: None)
    monkeypatch.chdir(NOTEBOOK.parent)
    monkeypatch.setattr(utils_module, "load_config", lambda path: config)

    def load_fake(name):
        torch.manual_seed(0)
        return FakeSeq2Seq(d_model=16, vocab_size=len(tokenizer)), tokenizer

    monkeypatch.setattr(model_module, "load_language_model", load_fake)

    namespace = {}
    for cell in read_notebook().cells:
        if cell.cell_type == "code":
            # The cells are this repository's own notebook; running them is the point of the test.
            exec(compile(cell.source, NOTEBOOK.name, "exec"), namespace)  # noqa: S102
    pyplot.close("all")

    assert namespace["scores"]["decoding"] == "free_generation"
    assert namespace["forced_scores"]["decoding"] == "teacher_forced"
    assert namespace["noise_scores"]["inputs"] == "gaussian_noise"
    assert len(namespace["history"]) == config["train"]["epochs"]
    assert namespace["dev_predictions"]
