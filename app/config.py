from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data'
MODEL_DIR = ROOT / 'artifacts'
MODEL_PATH = MODEL_DIR / 'ticket_classifier.joblib'
REPORT_DIR = ROOT / 'reports'
CATEGORIES = ('account', 'billing', 'service', 'technical')
QUEUES = {'account': 'Account Support', 'billing': 'Billing Operations',
          'service': 'Customer Service', 'technical': 'Technical Support'}
MAX_TEXT_LENGTH = 4000
