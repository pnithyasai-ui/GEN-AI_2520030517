
import time
import torch
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from evalkit import encode, generate, label, load_golden, load_model

app = FastAPI(title="Exp 11 - Sampling demo")

print("Loading model...")
tok, model = load_model()
GOLDEN = {g["question"]: g for g in load_golden()}
print("Model ready.")


class Knobs(BaseModel):
    question: str
    temperature: float = 0.7
    top_k: int = 0
    top_p: float = 1.0
    greedy: bool = False
    runs: int = 3


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/questions")
def questions():
    return list(GOLDEN.keys())


@app.post("/next_token")
def next_token(k: Knobs):
    with torch.no_grad():
        logits = model(**encode(tok, k.question)).logits[0, -1]

    t = max(k.temperature, 1e-5)
    probs = torch.softmax(logits / t, dim=-1)
    p, ids = torch.sort(probs, descending=True)
    p, ids = p[:15], ids[:15]
    cum = torch.cumsum(p, 0)

    rows = []
    for i in range(len(p)):
        in_k = k.top_k == 0 or i < k.top_k
        in_p = k.top_p >= 1.0 or (cum[i] - p[i]) < k.top_p

        rows.append({
            "token": tok.decode([ids[i].item()]),
            "p": round(p[i].item(), 4),
            "cum": round(cum[i].item(), 4),
            "kept": bool(in_k and in_p and not (k.greedy and i > 0))
        })

    return rows


@app.post("/generate")
def gen(k: Knobs):
    setting = {"greedy": True} if k.greedy else {
        "temperature": k.temperature,
        "top_k": k.top_k,
        "top_p": k.top_p
    }

    item = GOLDEN.get(k.question)
    out = []

    for seed in range(max(1, min(k.runs, 5))):
        t0 = time.perf_counter()
        ans = generate(tok, model, k.question, setting, seed)

        out.append({
            "seed": seed,
            "answer": ans,
            "words": len(ans.split()),
            "seconds": round(time.perf_counter() - t0, 1),
            "label": label(item, ans) if item else "not in golden set"
        })

    return out


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
