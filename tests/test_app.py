from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import DATA_DIR, CATEGORIES
from app.main import create_app, classify
from app.train import load_splits, train


@pytest.fixture(scope='session')
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp('model')
    path = root / 'model.joblib'
    metrics = train(DATA_DIR, path, root / 'reports')
    return path, metrics


@pytest.fixture
def client(trained):
    with TestClient(create_app(trained[0])) as instance:
        yield instance


def test_partitions():
    splits = load_splits(DATA_DIR)
    assert {k: len(v) for k,v in splits.items()} == {'train': 160, 'validation': 40, 'test': 60}
    assert all(set(v.category) == set(CATEGORIES) for v in splits.values())


def test_held_out_metrics(trained):
    m = trained[1]
    assert .70 <= m['weighted_f1'] <= 1.0
    assert sum(sum(row) for row in m['confusion_matrix']) == 60
    assert m['test_routing']['auto_routed'] + m['test_routing']['manual_review'] == 60


def test_health(client):
    assert client.get('/health').json() == {'status': 'ready'}


def test_ui(client):
    response = client.get('/')
    assert response.status_code == 200
    assert 'Session review history' in response.text
    assert '/predict' in response.text


@pytest.mark.parametrize('text,category', [
    ('There is a duplicate charge on my credit card.', 'billing'),
    ('The app crashes and displays a server error.', 'technical'),
    ('I forgot my password and cannot sign in to my account.', 'account'),
    ('Please schedule a service appointment with a technician.', 'service'),
])
def test_predictions(client, text, category):
    response = client.post('/predict', json={'text': text})
    assert response.status_code == 200
    body = response.json()
    assert body['category'] == category
    assert set(body['probabilities']) == set(CATEGORIES)
    assert sum(body['probabilities'].values()) == pytest.approx(1)
    assert body['confidence'] == max(body['probabilities'].values())
    assert body['needs_review'] == (body['confidence'] < body['threshold'])


@pytest.mark.parametrize('payload', [{}, {'text': ''}, {'text':'     '}, {'text':'123456'}, {'text':'x'*4001}, {'text': 12345}, {'text':None}])
def test_validation(client, payload):
    assert client.post('/predict', json=payload).status_code == 422


def test_unknown_vocabulary(client):
    body = client.post('/predict', json={'text': 'zyxwv qqqzzxv'}).json()
    assert body['needs_review'] is True
    assert body['route'] == 'Manual Review'
    assert body['reason'] == 'No recognized vocabulary'


def test_threshold_boundary(trained):
    import joblib
    bundle = joblib.load(trained[0])
    text = 'My payment receipt shows a duplicate charge.'
    score = classify(text, bundle).confidence
    bundle['threshold'] = score
    assert classify(text, bundle).needs_review is False
    bundle['threshold'] = min(1, score + .001)
    assert classify(text, bundle).needs_review is True


def test_untrained(tmp_path):
    with TestClient(create_app(tmp_path/'missing.joblib')) as client:
        assert client.get('/health').status_code == 503
        assert client.post('/predict', json={'text':'I need help with my account'}).status_code == 503


def test_low_confidence_manual_review(client):
    body = client.post('/predict', json={'text': 'Something is wrong.'}).json()
    assert body['confidence'] < body['threshold']
    assert body['needs_review'] is True
    assert body['route'] == 'Manual Review'
