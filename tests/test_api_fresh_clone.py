"""API tests that run on a FRESH CLONE (no datasets, checkpoint or saved indexes needed).

tests/test_api.py tests the real model and catalogue, so it is skipped on a fresh clone. This file loads the
same serving/api.py, but with a tiny fake search engine (6 catalogue items, a fixed 48-number "embedding")
and a fake type model whose not-clothing probability the test sets. Everything else is the real API code:
reading the upload, the size and format checks, the not-clothing refusal, ranking, badges, and the response.
So a reviewer can check the privacy claim (no file is written during a search) and the refusals without
downloading anything. What it does NOT test: the quality of the real model's results (tests/test_api.py and
the results log do that).

Run from the repo root:
    python -m pytest tests/test_api_fresh_clone.py -v
"""
import builtins
import importlib
import io
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import serving.badges as badges_module
import serving.engine as engine_module
from serving.badges import VOCAB

TYPES = list(VOCAB["evaluation"]["types"])
FAKE = {"not_clothing_prob": 0.0}             # what the fake type model says; each test sets it

# 6 catalogue images, written ONCE here at import (before any test looks at the temp folder)
CATALOGUE_DIR = tempfile.mkdtemp(prefix="dayfit_fake_catalogue_")
ITEMS = [("1", "Tshirts", "Red", (200, 30, 30)), ("2", "Shirts", "Blue", (30, 30, 200)),
         ("3", "Jeans", "Blue", (40, 60, 120)), ("4", "Trousers", "Black", (20, 20, 20)),
         ("5", "Casual Shoes", "White", (230, 230, 230)), ("6", "Jackets", "Green", (30, 150, 60))]
for item_id, _, _, rgb in ITEMS:
    Image.new("RGB", (60, 80), rgb).save(os.path.join(CATALOGUE_DIR, f"{item_id}.jpg"))


def embedding(image):
    """A fixed, model-free 'embedding': the 4 x 4 colour thumbnail, normalised (48 numbers)."""
    v = np.asarray(image.convert("RGB").resize((4, 4)), dtype=np.float32).ravel() + 1.0
    return v / np.linalg.norm(v)


class FakeRetriever:
    def __init__(self, catalog):
        self.item_ids = list(catalog["item_id"])
        self.features = np.stack([embedding(Image.open(p)) for p in catalog["image_path"]])

    def embed_query(self, image):
        return embedding(image)


class FakeEngine:
    def __init__(self, *args, **kwargs):
        self.catalogue = "evaluation"
        self.method = "finetuned_random"
        catalog = pd.DataFrame([dict(item_id=i, article_type=t, color=c, gender="Men",
                                     image_path=os.path.join(CATALOGUE_DIR, f"{i}.jpg")) for i, t, c, _ in ITEMS])
        self.retriever = FakeRetriever(catalog)
        self.item = catalog.set_index("item_id")


class FakeTypes:
    def __init__(self, *args, **kwargs):
        pass

    def analyse(self, image):
        return dict(group="tops", group_prob=0.95, outside_type="skirt", outside_prob=0.0,
                    not_clothing_type="a hand", not_clothing_prob=FAKE["not_clothing_prob"],
                    type_probs=np.full(len(TYPES), 1.0 / len(TYPES)))


# import serving/api.py with the fakes in place, then put everything back (tests/test_api.py keeps the real one)
_previous = sys.modules.pop("serving.api", None)
_real = engine_module.SearchEngine, badges_module.TypePredictor
_type_model = os.environ.pop("DAYFIT_TYPE_MODEL", None)
engine_module.SearchEngine, badges_module.TypePredictor = FakeEngine, FakeTypes
try:
    api = importlib.import_module("serving.api")
finally:
    engine_module.SearchEngine, badges_module.TypePredictor = _real
    sys.modules.pop("serving.api", None)
    if _previous is not None:
        sys.modules["serving.api"] = _previous
    if _type_model is not None:
        os.environ["DAYFIT_TYPE_MODEL"] = _type_model

api.not_clothing_tau = 0.5                     # fixed here, so the tests don't depend on the calibration file
client = TestClient(api.app)


def photo(rgb=(190, 40, 40)):
    buffer = io.BytesIO()                      # in memory only
    Image.new("RGB", (120, 160), rgb).save(buffer, format="JPEG", quality=95)
    return buffer.getvalue()


@pytest.fixture(autouse=True)
def garment_by_default():
    FAKE["not_clothing_prob"] = 0.01
    yield


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["not_clothing_check"] is True


def test_search_returns_five_results():
    r = client.post("/search", content=photo())
    assert r.status_code == 200
    answer = r.json()
    assert len(answer["results"]) == 5 and "refused" not in answer
    assert answer["results"][0]["item_id"] == "1"          # the red photo is closest to the red t-shirt


def test_search_writes_no_file(monkeypatch):
    """Privacy: during a search (upload over 1 MB) nothing is opened for writing and no temp file appears."""
    real_open = builtins.open
    writes = []

    def watching_open(file, mode="r", *args, **kwargs):
        if any(c in mode for c in "wax+"):
            writes.append(str(file))
        return real_open(file, mode, *args, **kwargs)

    big = photo() + b"\0" * (2 * 1024 * 1024)
    temp_before = set(os.listdir(tempfile.gettempdir()))
    monkeypatch.setattr(builtins, "open", watching_open)
    r = client.post("/search", content=big)
    monkeypatch.setattr(builtins, "open", real_open)
    assert r.status_code == 200
    assert writes == []
    assert set(os.listdir(tempfile.gettempdir())) - temp_before == set()


def test_not_clothing_is_refused():
    FAKE["not_clothing_prob"] = 0.9
    answer = client.post("/search", content=photo()).json()
    assert answer["refused"] == "not_clothing"
    assert answer["results"] == [] and answer["message"]


def test_search_anyway_skips_the_refusal():
    FAKE["not_clothing_prob"] = 0.9
    answer = client.post("/search", params={"force": "true"}, content=photo()).json()
    assert "refused" not in answer and len(answer["results"]) == 5


def test_below_threshold_is_not_refused():
    FAKE["not_clothing_prob"] = 0.49
    assert "refused" not in client.post("/search", content=photo()).json()


def test_too_large_is_refused():
    assert client.post("/search", content=b"\0" * (11 * 1024 * 1024)).status_code == 413


def test_not_an_image_is_refused():
    assert client.post("/search", content=b"this is not a photo").status_code == 400
