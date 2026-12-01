"""Package `cooking`: internals of `3_train_cooking.py` (model, losses, datasets, training loop)."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
