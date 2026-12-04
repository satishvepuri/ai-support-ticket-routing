"""Fit TF-IDF + logistic regression, tune routing on validation only, test once."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from app.config import CATEGORIES, DATA_DIR, MODEL_PATH, REPORT_DIR


def load_splits(data_dir):
    splits = {}
    seen = set()
    ids = set()
    for split in ('train', 'validation', 'test'):
        df = pd.read_csv(data_dir / f'{split}.csv', dtype=str, keep_default_na=False)
        if not {'ticket_id', 'text', 'category'}.issubset(df.columns):
            raise ValueError(f'Missing required columns in {split}')
        df['text'] = df['text'].str.strip()
        if set(df.category) != set(CATEGORIES) or df.text.eq('').any() or df.ticket_id.eq('').any():
            raise ValueError(f'Invalid or missing examples in {split}')
        normalized = df.text.str.lower().str.replace(r'\s+', ' ', regex=True)
        if normalized.duplicated().any() or seen.intersection(normalized) or df.ticket_id.duplicated().any() or ids.intersection(df.ticket_id):
            raise ValueError(f'Duplicate text or ID across/within partitions: {split}')
        seen.update(normalized)
        ids.update(df.ticket_id)
        splits[split] = df
    return splits


def build_pipeline():
    return Pipeline([
        ('tfidf', TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1, strip_accents='unicode')),
        ('classifier', LogisticRegression(C=5.0, max_iter=1000, random_state=42)),
    ])


def choose_threshold(model, validation):
    probs = model.predict_proba(validation.text)
    predictions = model.classes_[probs.argmax(axis=1)]
    scores = probs.max(axis=1)
    # Choose the lowest threshold >= 0.40 with >= 90% precision among routed validation examples.
    # Require at least 10 examples to avoid choosing a threshold from a tiny perfect subset.
    trials = []
    for t in (0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        mask = scores >= t
        n = int(mask.sum())
        acc = float(np.mean(predictions[mask] == validation.category.to_numpy()[mask])) if n else None
        trials.append({'threshold': t, 'routed': n, 'routed_accuracy': acc})
    selected = next((x['threshold'] for x in trials if x['routed'] >= 10 and x['routed_accuracy'] >= .90), 1.0)
    return selected, trials


def train(data_dir=DATA_DIR, model_path=MODEL_PATH, report_dir=REPORT_DIR):
    splits = load_splits(Path(data_dir))
    model = build_pipeline()
    model.fit(splits['train'].text, splits['train'].category)
    threshold, trials = choose_threshold(model, splits['validation'])
    test = splits['test']
    probabilities = model.predict_proba(test.text)
    predicted = model.classes_[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    known = model.named_steps['tfidf'].transform(test.text).getnnz(axis=1) > 0
    routed = (confidence >= threshold) & known
    metrics = {
        'dataset': 'Bundled hand-authored synthetic demo tickets' if Path(data_dir).resolve() == DATA_DIR.resolve() else 'User-provided partitions',
        'sklearn_version': sklearn.__version__, 'split_sizes': {k: len(v) for k, v in splits.items()},
        'accuracy': float(accuracy_score(test.category, predicted)),
        'weighted_f1': float(f1_score(test.category, predicted, average='weighted')),
        'macro_f1': float(f1_score(test.category, predicted, average='macro')),
        'classification_report': classification_report(test.category, predicted, labels=list(CATEGORIES), output_dict=True, zero_division=0),
        'confusion_matrix': confusion_matrix(test.category, predicted, labels=list(CATEGORIES)).tolist(),
        'labels': list(CATEGORIES), 'routing_threshold': threshold, 'validation_threshold_trials': trials,
        'test_routing': {'auto_routed': int(routed.sum()), 'manual_review': int((~routed).sum()),
                         'coverage': float(routed.mean()), 'routed_accuracy': float(np.mean(predicted[routed] == test.category.to_numpy()[routed])) if routed.any() else None},
    }
    model_path, report_dir = Path(model_path), Path(report_dir)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({'pipeline': model, 'threshold': threshold, 'sklearn_version': sklearn.__version__}, model_path)
    (report_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    pd.DataFrame({'ticket_id': test.ticket_id, 'actual': test.category, 'predicted': predicted,
                  'confidence': confidence, 'auto_routed': routed}).to_csv(report_dir / 'test_predictions.csv', index=False)
    print(json.dumps({k: metrics[k] for k in ('split_sizes','accuracy','weighted_f1','routing_threshold','test_routing')}, indent=2))
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DATA_DIR)
    args = parser.parse_args()
    train(data_dir=args.data_dir)
