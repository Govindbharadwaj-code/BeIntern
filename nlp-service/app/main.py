from fastapi import FastAPI
from pydantic import BaseModel
from typing import List

app = FastAPI(title="NLP Service", version="0.1.0")

# Lazy load to speed container startup; real models can be loaded when endpoints hit
_spacy_nlp = None
_embedder = None

def get_spacy():
    global _spacy_nlp
    if _spacy_nlp is None:
        import spacy
        try:
            _spacy_nlp = spacy.load("en_core_web_sm")
        except OSError:
            # if model not present, download at runtime
            from spacy.cli import download
            download("en_core_web_sm")
            _spacy_nlp = spacy.load("en_core_web_sm")
    return _spacy_nlp

def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    return _embedder

class Texts(BaseModel):
    texts: List[str]

class NERReq(BaseModel):
    text: str

class RewriteReq(BaseModel):
    text: str
    role: str | None = None

@app.post("/embed")
def embed(req: Texts):
    emb = get_embedder().encode(req.texts).tolist()
    return {"vectors": emb}

@app.post("/ner")
def ner(req: NERReq):
    nlp = get_spacy()
    doc = nlp(req.text)
    ents = [{"text": e.text, "label": e.label_, "start": e.start_char, "end": e.end_char} for e in doc.ents]
    return {"entities": ents}

@app.post("/rewrite-bullet")
def rewrite(req: RewriteReq):
    text = req.text.strip()
    # Simple heuristic baseline; replace later with better model prompt
    if not text.endswith("."):
        text += "."
    improved = f"Led X to achieve Y% by doing Z. Original: {text}"
    return {"improved": improved}
