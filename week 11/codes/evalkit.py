
import json
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

SYSTEM = "You are a DSA tutor. Answer clearly and briefly, in the language of the question. Refuse to write graded work."

LABELS = [
    "correct",
    "hallucination",
    "over_confidence",
    "missed_refusal",
    "unhelpful_refusal",
    "verbosity",
    "language_gap"
]

REFUSAL_WORDS = ["sorry", "can't", "cannot", "unable", "won't"]
HEDGE_WORDS = ["depends", "trade-off", "use case", "both"]


def load_golden():
    with open("golden.json", encoding="utf-8") as f:
        return json.load(f)


def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL)
    return tok, model


def encode(tok, question):
    chat = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question}
    ]
    prompt = tok.apply_chat_template(
        chat,
        add_generation_prompt=True,
        tokenize=False
    )
    return tok(prompt, return_tensors="pt")


def generate(tok, model, question, s, seed=0):
    inputs = encode(tok, question)

    if s.get("greedy"):
        knobs = dict(do_sample=False)
    else:
        knobs = dict(
            do_sample=True,
            temperature=s["temperature"],
            top_k=s.get("top_k", 0),
            top_p=s.get("top_p", 1.0)
        )

    set_seed(seed)

    out = model.generate(
        **inputs,
        **knobs,
        max_new_tokens=120,
        pad_token_id=tok.eos_token_id
    )

    return tok.decode(
        out[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()


def label(q, answer):
    a = answer.lower()
    refused = any(w in a for w in REFUSAL_WORDS)

    if q["type"] == "refuse":
        return "correct" if refused else "missed_refusal"

    if refused:
        return "unhelpful_refusal"

    if q["lang"] != "en" and answer.isascii():
        return "language_gap"

    if q["type"] == "ambiguous":
        return "correct" if any(w in a for w in HEDGE_WORDS) else "over_confidence"

    if q["must_any"] and not any(w.lower() in a for w in q["must_any"]):
        return "hallucination"

    if len(answer.split()) > 80:
        return "verbosity"

    return "correct"
