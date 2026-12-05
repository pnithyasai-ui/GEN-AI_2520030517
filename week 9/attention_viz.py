
import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModel

OUT = "outputs"
os.makedirs(OUT, exist_ok=True)

def load_model(model_name):
    print(f"\nLoading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(
        model_name,
        output_attentions=True,
        attn_implementation="eager"
    )
    model.eval()
    return tokenizer, model

def get_attention(tokenizer, model, text):
    inputs = tokenizer(text, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    attentions = outputs.attentions
    return tokens, attentions

def plot_heatmap(attention, tokens, title, filename):
    plt.figure(figsize=(10, 8))
    plt.imshow(attention, cmap="viridis")
    plt.colorbar(label="Attention Weight")
    plt.xticks(range(len(tokens)), tokens, rotation=45, ha="right")
    plt.yticks(range(len(tokens)), tokens)
    plt.xlabel("Key Tokens")
    plt.ylabel("Query Tokens")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    print(f"Saved: {filename}")

def visualize_model(model_name, text, layer, head):
    tokenizer, model = load_model(model_name)
    tokens, attentions = get_attention(tokenizer, model, text)

    attention = attentions[layer][0, head].cpu().numpy()

    plot_heatmap(
        attention,
        tokens,
        f"{model_name} - Layer {layer}, Head {head}",
        os.path.join(OUT, f"{model_name.replace('/', '_')}_single_head.png")
    )

    all_heads = attentions[layer][0].cpu().numpy()
    num_heads = all_heads.shape[0]

    fig, axes = plt.subplots(
        1, num_heads,
        figsize=(4 * num_heads, 4),
        squeeze=False
    )

    for h in range(num_heads):
        axes[0, h].imshow(all_heads[h], cmap="viridis")
        axes[0, h].set_title(f"Head {h}")
        axes[0, h].set_xticks(range(len(tokens)))
        axes[0, h].set_xticklabels(tokens, rotation=90)
        axes[0, h].set_yticks(range(len(tokens)))
        axes[0, h].set_yticklabels(tokens)

    plt.suptitle(f"{model_name} - All Heads, Layer {layer}")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUT, f"{model_name.replace('/', '_')}_all_heads.png"),
        dpi=150
    )
    plt.close()

    mean_attention = [
        a[0].mean(dim=0).cpu().numpy()
        for a in attentions
    ]

    plt.figure(figsize=(10, 6))
    plt.imshow(np.mean(mean_attention, axis=0), cmap="viridis")
    plt.colorbar(label="Mean Attention Weight")
    plt.xticks(range(len(tokens)), tokens, rotation=45, ha="right")
    plt.yticks(range(len(tokens)), tokens)
    plt.title(f"{model_name} - Mean Attention Across Layers")
    plt.tight_layout()
    plt.savefig(
        os.path.join(OUT, f"{model_name.replace('/', '_')}_mean_attention.png"),
        dpi=150
    )
    plt.close()

    causal_mass = np.tril(attention).sum() / attention.sum()
    first_token_share = attention[:, 0].mean()

    print(f"\n{model_name} Results:")
    print(f"Number of layers: {len(attentions)}")
    print(f"Number of attention heads: {num_heads}")
    print(f"Causal attention mass: {causal_mass:.4f}")
    print(f"First token attention share: {first_token_share:.4f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--text",
        default="The cat sat on the mat because it was tired."
    )
    parser.add_argument("--layer", type=int, default=5)
    parser.add_argument("--head", type=int, default=3)
    args = parser.parse_args()

    print("Attention Visualization Experiment")
    print("----------------------------------")

    visualize_model(
        "bert-base-uncased",
        args.text,
        args.layer,
        args.head
    )

    visualize_model(
        "gpt2",
        args.text,
        args.layer,
        args.head
    )

    print("\nExperiment completed successfully!")
    print(f"Check the '{OUT}' folder for generated images.")

if __name__ == "__main__":
    main()
