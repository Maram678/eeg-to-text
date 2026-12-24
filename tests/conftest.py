"""Shared fixtures: a small synthetic ZuCo-style corpus and a configuration that fits on a CPU."""

import numpy as np
import pytest
from fakes import (
    NUM_CHANNELS,
    TASK_A,
    TASK_B,
    FakeTokenizer,
    make_config,
    make_task,
    write_task,
)


@pytest.fixture
def corpus(tmp_path):
    """Two pickled task files with three subjects each. Returns (paths, tasks)."""
    rng = np.random.default_rng(0)
    tasks = [
        make_task(rng, TASK_A, num_channels=NUM_CHANNELS),
        make_task(rng, TASK_B, num_channels=NUM_CHANNELS),
    ]
    paths = [
        write_task(tmp_path / "taskA-dataset.pickle", tasks[0]),
        write_task(tmp_path / "taskB-dataset.pickle", tasks[1]),
    ]
    return paths, tasks


@pytest.fixture
def config(tmp_path, corpus):
    paths, _ = corpus
    return make_config(tmp_path, paths)


@pytest.fixture
def tokenizer():
    return FakeTokenizer(TASK_A + TASK_B)
