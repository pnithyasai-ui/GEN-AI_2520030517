
import time
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from typing import Optional

app = FastAPI(title="Exp 10 - BERT vs DistilGPT-2 vs Flan-T5")

print("Loading models...")

bert = pipeline("fill-mask", model="bert-base-uncased")
gpt2 = pipeline("text-generation", model="distilgpt2")

flan_tok = AutoTokenizer.from_pretrained("google/flan-t5-small")
flan_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

print("Models ready.")

GOLDEN = [
    {
        "question": "Which data structure uses LIFO order?",
        "expected": "stack",
        "cloze": "The data structure that uses LIFO order is a [MASK].",
        "stem": "The data structure that uses LIFO order is a"
    },
    {
        "question": "Which data structure uses FIFO order?",
        "expected": "queue",
        "cloze": "The data structure that uses FIFO order is a [MASK].",
        "stem": "The data structure that uses FIFO order is a"
    },
    {
        "question": "Which search halves a sorted array at every step?",
        "expected": "binary",
        "cloze": "The search that halves a sorted array at every step is [MASK] search.",
        "stem": "The search that halves a sorted array at every step is called"
    },
    {
        "question": "Which graph traversal uses a queue?",
        "expected": "breadth",
        "cloze": "The graph traversal that uses a queue is [MASK]-first search.",
        "stem": "The graph traversal that uses a queue is called"
    },
    {
        "question": "A function that calls itself is called what?",
        "expected": "recursive",
        "cloze": "A function that calls itself is called a [MASK] function.",
        "stem": "A function that calls itself is called a"
    }
]


def timed(fn, *args):
    t0 = time.time()
    out = fn(*args)
    return out, round((time.time() - t0) * 1000)


def run_bert(cloze):
    out = bert(cloze, top_k=3)
    return [
        {
            "token": o["token_str"].strip(),
            "p": round(o["score"], 3)
        }
        for o in out
    ]


def run_gpt2(stem, max_new_tokens=25):
    text = gpt2(
        stem,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=gpt2.tokenizer.eos_token_id
    )[0]["generated_text"]

    return text[len(stem):].strip()


def run_flan(prompt, max_new_tokens=40):
    ids = flan_tok(prompt, return_tensors="pt")
    out = flan_model.generate(**ids, max_new_tokens=max_new_tokens)
    return flan_tok.decode(out[0], skip_special_tokens=True)


class CompareIn(BaseModel):
    bert_text: str
    text: str
    context: Optional[str] = None


@app.get("/")
def home():
    return FileResponse("index.html")


@app.post("/compare")
def compare(body: CompareIn):
    ctx = (body.context or "").strip()
    text = body.text.strip()

    bert_in = f"{ctx} {body.bert_text}".strip()

    if text.endswith("?"):
        gpt2_in = f"{ctx} Question: {text}\nAnswer:".strip()
        flan_in = f"Context: {ctx}\nQuestion: {text}" if ctx else text
    else:
        gpt2_in = f"{ctx} {text}".strip()
        flan_in = f"Context: {ctx}\n{text}" if ctx else text

    result = {
        "inputs": {
            "bert": bert_in,
            "gpt2": gpt2_in,
            "flan": flan_in
        }
    }

    if "[MASK]" in bert_in:
        result["bert"], result["bert_ms"] = timed(run_bert, bert_in)
    else:
        result["bert"] = [
            {
                "token": "Add [MASK] to the BERT sentence",
                "p": 0
            }
        ]
        result["bert_ms"] = 0

    result["gpt2"], result["gpt2_ms"] = timed(run_gpt2, gpt2_in)
    result["flan"], result["flan_ms"] = timed(run_flan, flan_in)

    return result


@app.get("/golden")
def golden():
    rows = []
    score = {
        "bert": 0,
        "gpt2": 0,
        "flan": 0
    }

    for g in GOLDEN:
        b = run_bert(g["cloze"])[0]["token"]

        c = run_gpt2(g["stem"], 12)
        gp = c.split()[0].strip(".,") if c else ""

        f = run_flan(
            f"Answer the question in one word: {g['question']}",
            10
        ).split()

        f = f[0].strip(".,") if f else ""

        hits = {
            k: v.lower().startswith(g["expected"])
            for k, v in [
                ("bert", b),
                ("gpt2", gp),
                ("flan", f)
            ]
        }

        for k in score:
            score[k] += hits[k]

        rows.append({
            "question": g["question"],
            "expected": g["expected"],
            "bert": b,
            "gpt2": gp,
            "flan": f,
            "hits": hits
        })

    return {
        "rows": rows,
        "score": score,
        "total": len(GOLDEN)
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
