"""FastAPI service with a same-origin browser review interface."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from app.config import MAX_TEXT_LENGTH, MODEL_PATH, QUEUES

Category = Literal['account', 'billing', 'service', 'technical']


class Ticket(BaseModel):
    text: str = Field(min_length=5, max_length=MAX_TEXT_LENGTH)

    @field_validator('text', mode='before')
    @classmethod
    def clean_text(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator('text')
    @classmethod
    def meaningful_text(cls, value):
        if sum(c.isalpha() for c in value) < 3:
            raise ValueError('Provide a meaningful support request with at least three letters.')
        return value


class Prediction(BaseModel):
    category: Category
    confidence: float
    threshold: float
    route: str
    needs_review: bool
    reason: str
    probabilities: dict[Category, float]


def classify(text, bundle):
    model, threshold = bundle['pipeline'], bundle['threshold']
    probabilities = model.predict_proba([text])[0]
    best = int(probabilities.argmax())
    category = str(model.classes_[best])
    confidence = float(probabilities[best])
    known = bool(model.named_steps['tfidf'].transform([text]).nnz)
    review = not known or confidence < threshold
    reason = 'No recognized vocabulary' if not known else 'Below routing threshold' if review else 'Meets routing threshold'
    return Prediction(category=category, confidence=confidence, threshold=threshold,
                      route='Manual Review' if review else QUEUES[category], needs_review=review,
                      reason=reason, probabilities={str(k): float(v) for k,v in zip(model.classes_, probabilities)})


def create_app(model_path: Path = MODEL_PATH):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.bundle = None
        if model_path.is_file():
            # Only load locally trained, trusted model files. Joblib is not safe for arbitrary uploads.
            bundle = joblib.load(model_path)
            if bundle['sklearn_version'] != sklearn.__version__:
                raise RuntimeError('Model version mismatch; rerun python -m app.train')
            app.state.bundle = bundle
        yield
        app.state.bundle = None

    app = FastAPI(title='Support Ticket Classification API', version='1.0.0', lifespan=lifespan)

    @app.get('/', include_in_schema=False)
    def index():
        return FileResponse(Path(__file__).with_name('index.html'))

    @app.get('/health')
    def health(request: Request):
        if request.app.state.bundle is None:
            raise HTTPException(status_code=503, detail='Model not trained. Run python -m app.train and restart.')
        return {'status': 'ready'}

    @app.post('/predict', response_model=Prediction)
    def predict(ticket: Ticket, request: Request):
        if request.app.state.bundle is None:
            raise HTTPException(status_code=503, detail='Model not trained. Run python -m app.train and restart.')
        return classify(ticket.text, request.app.state.bundle)

    return app


app = create_app()
