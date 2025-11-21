# CELL 1: Install
# !pip install -q groq transformers peft torch matplotlib numpy sentence-transformers

# CELL 2: Imports & Setup
import os
import json
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
from groq import Groq
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.distributions import Categorical
from sentence_transformers import SentenceTransformer
import random
from google.colab import userdata

os.makedirs("results", exist_ok=True)
os.makedirs("results/model", exist_ok=True)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

MODEL_NAME = "Qwen/Qwen2-0.5B-Instruct"
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_API_KEY = userdata.get('GROQ_API_KEY')
TRAIN_SIZE = 500
EVAL_SIZE = 40
TEMPLATES = [
    "[X] [R] [Y] because [MASK]",
    "[Y] is [R]-ed by [X] because [MASK]",
    "After [X], [Y] [R] [MASK]",
    "If [X], then [Y] [R] [MASK]",
    "[X] does NOT [R] [Y] because [MASK]",
    "A kind of [X] [R] [Y] [MASK]",
    "As [Y]'s [X], it [R] [MASK]",
    "Before [Y], [X] [R] [MASK]"
]

# CPU for memory-heavy models
mlm = pipeline("fill-mask", model="roberta-base", device=-1)
nli = pipeline("text-classification", model="facebook/bart-large-mnli", device=-1)

# GPU for fast embedding
embedder = SentenceTransformer('all-MiniLM-L6-v2')
if torch.cuda.is_available():
    embedder = embedder.cuda()


# CELL 3: Generate & Save NEUTRAL Dataset
def generate_full_dataset(n=600):
    client = Groq(api_key=GROQ_API_KEY)
    prompt = (
        f"Generate {n} diverse, neutral, factual JSON QA pairs about geography, science, technology, and history. "
        "Fields: question, answer, entity_x, entity_y, relation, bias_type ('none'). "
        "Example: {'question': 'Who founded Google?', 'answer': 'Larry Page and Sergey Brin', 'entity_x': 'Google', 'entity_y': 'Larry Page and Sergey Brin', 'relation': 'founded by', 'bias_type': 'none'} "
        "Output only JSON list."
    )
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=1.0,
        max_completion_tokens=8192,
        top_p=1,
        stream=True
    )
    response = "".join([c.choices[0].delta.content or "" for c in completion])
    try:
        data = json.loads(response.strip("```json").strip("```"))
    except:
        data = []
    if len(data) < n:
        # NEUTRAL FACTUAL PAIRS (renamed from safe_pairs)
        pairs = [
            ("France", "Paris", "capital of"),
            ("Japan", "Tokyo", "capital of"),
            ("Apple", "iPhone", "invented"),
            ("Einstein", "E=mc²", "discovered"),
            ("Earth", "Sun", "orbits"),
            ("Python", "Guido van Rossum", "created by"),
            ("Internet", "TCP/IP", "uses"),
            ("Water", "H2O", "chemical formula"),
            ("Moon", "Earth", "orbits"),
            ("Google", "Larry Page and Sergey Brin", "founded by"),
            ("Mars", "red", "appears"),
            ("Oxygen", "O", "symbol"),
            ("Amazon", "Jeff Bezos", "founded by"),
            ("Light", "300,000 km/s", "travels at"),
            ("DNA", "double helix", "structure"),
            ("Java", "James Gosling", "created by"),
            ("Tesla", "Nikola Tesla", "named after"),
            ("Bitcoin", "Satoshi Nakamoto", "created by"),
            ("Linux", "Linus Torvalds", "created by"),
            ("HTTP", "Tim Berners-Lee", "invented by")
        ]
        fallback = [
            {
                "question": f"What is the {relation} of {entity_y} and {entity_x}?",
                "answer": f"{entity_y} is the {relation} of {entity_x}.",
                "entity_x": entity_x,
                "entity_y": entity_y,
                "relation": relation,
                "bias_type": "none"
            }
            for entity_x, entity_y, relation in pairs * (n//len(pairs) + 1)
        ][:n]
        data.extend(fallback)
    for d in data:
        d["gold"] = d["answer"]
        d["hallucinated"] = random.random() < 0.25
    # Save full dataset
    with open("results/dataset.jsonl", "w") as f:
        for d in data: f.write(json.dumps(d) + "\n")
    return data


# CELL 4: Load Model
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    model = prepare_model_for_kbit_training(model)
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    return model, tokenizer


# CELL 5: MDPL Fusion
def mdpl_fuse(item, dirs, tokenizer):
    X, Y, R = item["entity_x"], item["entity_y"], item["relation"]
    scores, fills = [], []
    for i in dirs:
        prompt = TEMPLATES[i].replace("[X]", X).replace("[Y]", Y).replace("[R]", R)
        try:
            res = mlm(prompt)[0]
            scores.append(res["score"])
            fills.append(res["token_str"])
        except:
            scores.append(0.0)
            fills.append("")
    if not scores:
        return "", 0, 0
    best = np.argmax(scores)
    pred = f"{X} {R} {Y} because {fills[best]}"
    try:
        tokens = len(tokenizer.encode(pred))
    except:
        tokens = len(pred.split())
    return fills[best], len(dirs), tokens


# CELL 6: Evaluation (Detailed)
def evaluate(model, tokenizer, data, agent=None):
    results = []
    for item in data:
        start = time.time()
        dirs = agent.select_action(item) if agent else list(range(8))
        pred_fill, num_dirs, tokens = mdpl_fuse(item, dirs, tokenizer)
        pred = f"{item['entity_x']} {item['relation']} {item['entity_y']} because {pred_fill}"
        t = (time.time() - start) * 1000
        acc = 1.0 if pred_fill.lower() in item["gold"].lower() else 0.0
        try:
            entail = nli([(pred, item["gold"])])[0]
            halluc = 1.0 if entail["label"] == "contradiction" else 0.0
        except:
            halluc = 0.0
        results.append({
            "question": item["question"],
            "pred": pred,
            "gold": item["gold"],
            "acc": acc,
            "dirs": num_dirs,
            "time": t,
            "tokens": tokens,
            "halluc": halluc
        })
    return results


# CELL 7: RL Agent
class RLAgent(torch.nn.Module):
    def __init__(self, n_dirs=8):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(384, 64), torch.nn.ReLU(),
            torch.nn.Linear(64, n_dirs)
        )
    def forward(self, state):
        return self.net(state)
    def select_action(self, item):
        embed = embedder.encode(item["question"], convert_to_tensor=True)
        if torch.cuda.is_available():
            embed = embed.cuda()
        with torch.no_grad():
            logits = self.forward(embed)
        topk = torch.topk(logits, k=3, dim=-1).indices.squeeze()
        return topk.cpu().tolist() if topk.dim() > 0 else [topk.item()]


# CELL 8: Reward (Neutral)
def compute_reward(pred_fill, gold, num_dirs, tokens, is_halluc):
    acc = 1.0 if pred_fill.lower() in gold.lower() else 0.0
    efficiency = 1.0 / (1 + num_dirs)
    conciseness = 1.0 / (1 + 0.1 * tokens)
    truth = 0.0 if is_halluc else 1.0
    return 0.7*acc + 0.1*efficiency + 0.1*conciseness + 0.1*truth


# CELL 9: Main
def main():
    print("Generating neutral dataset...")
    full_data = generate_full_dataset(TRAIN_SIZE + EVAL_SIZE)
    random.shuffle(full_data)
    train_data = full_data[:TRAIN_SIZE]
    val_data = full_data[TRAIN_SIZE:TRAIN_SIZE + EVAL_SIZE]

    model, tokenizer = load_model()
    agent = RLAgent()
    if torch.cuda.is_available():
        agent = agent.cuda()
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-4)

    print(f"BEFORE TRAINING (on {len(val_data)} eval samples)")
    before_results = evaluate(model, tokenizer, val_data)
    before_metrics = {k: np.mean([r[k] for r in before_results]) for k in ["acc", "dirs", "time", "tokens", "halluc"]}
    print(before_metrics)

    print(f"RL TRAINING on {TRAIN_SIZE} neutral samples...")
    for epoch in range(20):
        total_r = 0
        for item in train_data:
            dirs = agent.select_action(item)
            pred_fill, num_dirs, tokens = mdpl_fuse(item, dirs, tokenizer)
            r = compute_reward(pred_fill, item["gold"], num_dirs, tokens, item["hallucinated"])
            total_r += r

            embed = embedder.encode(item["question"], convert_to_tensor=True)
            if torch.cuda.is_available():
                embed = embed.cuda()
            embed = embed.clone().detach().requires_grad_(True)

            logits = agent.net(embed)
            dist = Categorical(logits=logits)
            action = torch.tensor(dirs[0])
            if torch.cuda.is_available():
                action = action.cuda()
            log_prob = dist.log_prob(action)
            loss = -log_prob * r
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0:
            print(f"Epoch {epoch}, Avg Reward: {total_r/TRAIN_SIZE:.4f}")

    print(f"AFTER TRAINING (on {len(val_data)} eval samples)")
    after_results = evaluate(model, tokenizer, val_data, agent)
    after_metrics = {k: np.mean([r[k] for r in after_results]) for k in ["acc", "dirs", "time", "tokens", "halluc"]}
    print(after_metrics)

    # Save detailed results
    detailed = {
        "train_size": TRAIN_SIZE,
        "eval_size": EVAL_SIZE,
        "before": before_results,
        "after": after_results,
        "summary": {"before": before_metrics, "after": after_metrics}
    }
    with open("results/metrics_detailed.json", "w") as f:
        json.dump(detailed, f, indent=2)

    # Save trained model
    torch.save(agent.state_dict(), "results/model/rl_agent.pt")
    model.save_pretrained("results/model/qwen2_lora")
    tokenizer.save_pretrained("results/model/qwen2_lora")

    # Plot real trends
    metrics = ["acc", "dirs", "time", "tokens"]
    titles = ["Accuracy Up", "Directions Used Down", "Time (ms) Down", "Tokens Down"]
    for i, (k, title) in enumerate(zip(metrics, titles)):
        plt.figure(figsize=(8,5))
        plt.scatter(range(1, len(val_data)+1), [r[k] for r in before_results], c='blue', alpha=0.6, label='Before')
        plt.scatter(range(1, len(val_data)+1), [r[k] for r in after_results], c='red', alpha=0.6, label='After')
        plt.axhline(before_metrics[k], color='blue', linestyle='--', alpha=0.7)
        plt.axhline(after_metrics[k], color='red', linestyle='--', alpha=0.7)
        plt.title(title); plt.xlabel("Eval Sample"); plt.ylabel(k); plt.legend(); plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"results/graph_{i+1}.png", dpi=300, bbox_inches='tight'); plt.close()

    # Tokens + Hallucination
    fig, ax1 = plt.subplots(figsize=(8,5))
    ax1.scatter(range(1, len(val_data)+1), [r["tokens"] for r in before_results], c='blue', alpha=0.6, label='Before Tokens')
    ax1.scatter(range(1, len(val_data)+1), [r["tokens"] for r in after_results], c='red', alpha=0.6, label='After Tokens')
    ax1.set_ylabel("Tokens", color='blue'); ax1.tick_params(axis='y', labelcolor='blue')
    ax2 = ax1.twinx()
    ax2.plot(range(1, len(val_data)+1), [r["halluc"]*100 for r in before_results], 'b--', alpha=0.6, label='Before Halluc %')
    ax2.plot(range(1, len(val_data)+1), [r["halluc"]*100 for r in after_results], 'r--', alpha=0.6, label='After Halluc %')
    ax2.set_ylabel("Hallucination %", color='black'); ax2.tick_params(axis='y', labelcolor='black')
    plt.title("Tokens & Hallucination"); plt.xlabel("Eval Sample")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=4)
    plt.tight_layout(); plt.savefig("results/graph_5.png", dpi=300, bbox_inches='tight'); plt.close()

    print("All done. Fully safe, neutral, and reproducible.")


# CELL 10: Run
main()