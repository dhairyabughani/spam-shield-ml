import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from app import create_app  # noqa: E402
from spamshield.data import load_dataset  # noqa: E402
from spamshield.model import train  # noqa: E402

SAMPLE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "sample_sms.csv")


@pytest.fixture(scope="module")
def trained_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    train(SAMPLE, str(out))
    return out


@pytest.fixture()
def client(trained_dir):
    app = create_app(str(trained_dir / "spam_model.joblib"))
    return app.test_client()


def test_load_dataset_labels():
    texts, labels = load_dataset(SAMPLE)
    assert len(texts) == len(labels) > 100
    assert set(labels) == {0, 1}


def test_load_uci_tsv_format(tmp_path):
    f = tmp_path / "uci.tsv"
    f.write_text("ham\tsee you at lunch\nspam\tWIN a free prize now\n")
    texts, labels = load_dataset(f)
    assert labels == [0, 1]


def test_training_writes_metrics(trained_dir):
    assert (trained_dir / "spam_model.joblib").exists()
    assert (trained_dir / "metrics.json").exists()


def test_api_flags_spam_and_ham(client):
    spam = client.post("/api/predict", json={"text": "Congratulations! You won a free cash prize, call now"})
    ham = client.post("/api/predict", json={"text": "Can you send me the maths notes from class?"})
    assert spam.get_json()["label"] == "spam"
    assert ham.get_json()["label"] == "ham"


def test_api_requires_text(client):
    assert client.post("/api/predict", json={}).status_code == 400


def test_web_form_renders_result(client):
    resp = client.post("/", data={"text": "URGENT: claim your free prize now"})
    assert resp.status_code == 200
    assert b"SPAM" in resp.data


def test_health(client):
    assert client.get("/health").get_json()["model_loaded"] is True
