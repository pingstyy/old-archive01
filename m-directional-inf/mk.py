---
## ✅ Framework: Dynamic Reward Shaping for Better Trajectories
### 1. Define the objective and trajectories
* You have an RL task (or reasoning/LLM task) where you can define **trajectories** (sequences of state → action → state) or reasoning chains.
* You want the agent not only to reach the “correct” end state, but also to prefer **“good” or “novel” better approaches/trajectories** over mediocre ones.
* You also want to penalize **drift**, i.e., reasoning or actions that deviate away from promising sub‑trajectories.
### 2. Use PBRS as a foundation
* Standard PBRS:
  [
  R'(s,a,s') = R(s,a,s') + \gamma,\Phi(s') - \Phi(s)
  ]
  where ( \Phi(s) ) is a potential function.
* This ensures that shaping does not change the optimal policy (if done properly) — so you preserve correctness.
  ([ifaamas.org][1])
* You want to extend this to **dynamic** behavior: let ( \Phi ) (or even the shaping reward component) vary or adapt during training, to encourage new good trajectories and penalize drift.

### 3. Add intrinsic motivation + dynamic shaping

* Use intrinsic reward signals (novelty, surprise, trajectory quality, improvement) as part of shaping. E.g., rewarding when agent finds a *new better trajectory* than previous best.
* Also penalize when agent repeats a bad trajectory or drifts away from promising approaches (via negative shaping).
* Adaptively scale these shaping signals: when the agent is stuck or repeating, increase exploratory shaping; when agent is making good progress, reduce exploratory shaping and focus on refining good trajectories.

### 4. Combined reward structure

Putting it together:
[
R_{\rm total}(s,a,s') = R_{\rm extrinsic}(s,a,s') + \underbrace{\gamma,\Phi_t(s') - \Phi_t(s)}*{\text{PBRS part}} ;+; \underbrace{r*{\rm intrinsic}(s,a,s')}*{\text{exploration / novelty reward}} ;-; \underbrace{p*{\rm drift}(s,a,s')}_{\text{penalty for drift}}
]

* ( \Phi_t ) is a **time‑varying potential** (depends on training step (t)).
* ( r_{\rm intrinsic} ) might reward new/novel good paths, improvement over past trajectories.
* ( p_{\rm drift} ) penalizes actions that go far off promising sub‐trajectories, or repeated ineffective loops.

### 5. Implementation outline

* Maintain a **record of best trajectories** found so far (by reward, or quality metrics)
* Define “promising” trajectories = those better than previous baseline; define “drift” as deviating significantly from those or looping without improvement.
* Let ( \Phi_t(s) ) be derived from e.g., a value estimate of state (s) with respect to best trajectory, or distance (in subproblem/trajectory space) to a good state. Possibly update ( \Phi_t ) over time (making it dynamic) using e.g., linear shift or learning (see Müller & Kudenko). ([CatalyzeX][2])
* Use an RL algorithm (Q‑learning, DQN, PPO) and add the shaping reward terms.
* Use intrinsic/novelty reward frameworks (see e.g., Impact‑Driven Exploration (RIDE) paper) for the exploration part. ([Emergent Mind][3])
* Monitor: sample‐efficiency, improved quality of trajectories, avoidance of drift/loops.

---

## 📚 Key Papers to Build On

* “Dynamic Potential‑Based Reward Shaping” by Devlin & Kudenko (2012) — extends PBRS to allow dynamic potentials while preserving optimal policy invariance. ([ifaamas.org][1])
* “Improving the Effectiveness of Potential‑Based Reward Shaping in Reinforcement Learning” (2025) by Müller & Kudenko — analyses how potential shaping effectiveness depends on initial Q‑values/external reward; proposes linear shift of potential. ([arxiv.org][4])
* “Automatic Intrinsic Reward Shaping for Exploration in Deep Reinforcement Learning” (AIRS, 2023) — adaptive selection of shaping function based on performance. ([Proceedings of Machine Learning Research][5])
* “Redeeming Intrinsic Rewards via Constrained Optimization” (2022) — overview of intrinsic/extrinsic reward tradeoffs. ([arxiv.org][6])
* “Reward Shaping with Dynamic Trajectory Aggregation” (Okudo & Yamada 2021) — uses dynamic trajectory aggregation for shaping. ([CatalyzeX][7])

---

## 🧠 How This Meets Your Goals

* **Rewards correct or new better trajectories**: By using the history of best trajectories + dynamic shaping/intrinsic reward for novelty/improvement.
* **Penalizes wrong ones / drift**: With a penalty term for deviation or loops (drift), and shaping that encourages staying on promising subtrajectories.
* **Dynamic reward shaping**: The potential ( \Phi_t ) and/or intrinsic reward scale adapts during training, so the agent’s reward structure evolves.
* **Achievable**: Yes — using small environments, track baseline trajectories, incorporate shaping; fairly lightweight compared to huge compute.

---

## ⚠️ Key Considerations and Pitfalls

* **Preserving optimal policy**: With PBRS you normally must ensure shaping doesn’t change which policy is optimal. When you add intrinsic rewards or penalty terms, you must check you aren’t biasing toward sub‑optimal policies. The “action‑dependent” shaping paper (Forbes et al., 2025) shows how to do more flexible shaping while preserving optimality. ([Proceedings of Machine Learning Research][8])
* **Balancing exploration vs exploitation**: Too much intrinsic reward can distract from the true task; too little can lead to no exploration. The adaptive methods help here (AIRS, etc.).
* **Drift definition & detection**: You’ll need a robust way to define what constitutes “drift” in your domain.
* **Computational overhead**: Tracking trajectories, computing novelty/improvement metrics, updating potentials adds complexity. Keep it light for low‑compute use.
* **Hyperparameter tuning**: Additional shaping means more parameters (scales, decay rates, penalty weights). Keep experiments controlled and possibly do ablations.

---

## 🔧 Example Pseudocode Sketch

```python
initialize RL agent
initialize best_trajectory_reward = ‑∞
initialize trajectory_archive = []

for episode = 1 … N:
    s = env.reset()
    trajectory = []
    total_extrinsic = 0
    for t = 1 … T:
        a = agent.select_action(s)
        s_prime, r_ext, done = env.step(a)
        trajectory.append((s,a,s_prime))
        total_extrinsic += r_ext

        # shaping: compute potential difference
        phi_s = Phi(s, best_trajectory_reward, trajectory_archive, t)
        phi_s_prime = Phi(s_prime, best_trajectory_reward, trajectory_archive, t+1)
        r_shaping_pbrs = γ * phi_s_prime - phi_s

        # intrinsic reward: novelty/improvement
        r_intrinsic = compute_intrinsic(s,a,s_prime, trajectory_archive)

        # drift penalty: negative reward if entering bad region or looping
        r_drift = compute_penalty(s,a,s_prime, trajectory_archive)

        r_total = r_ext + r_shaping_pbrs + r_intrinsic ‑ r_drift

        agent.observe(s, a, r_total, s_prime, done)
        s = s_prime
        if done: break

    # update trajectory archive: if this episode better than best
    if total_extrinsic > best_trajectory_reward:
        best_trajectory_reward = total_extrinsic
        trajectory_archive.append(trajectory)
    agent.train_update()
```

---

(with hypothesis, methodology, experiments, expected results) specifically for this combined PBRS + dynamic shaping + drift penalty framework.

[1]: https://www.ifaamas.org/Proceedings/aamas2012/papers/2C_3.pdf?utm_source=chatgpt.com "Dynamic Potential-Based Reward Shaping"
[2]: https://www.catalyzex.com/paper/improving-the-effectiveness-of-potential?utm_source=chatgpt.com "Improving the Effectiveness of Potential-Based Reward Shaping in Reinforcement Learning"
[3]: https://www.emergentmind.com/articles/2002.12292?utm_source=chatgpt.com "RIDE: Impact-Driven Intrinsic Rewards for RL"
[4]: https://arxiv.org/abs/2502.01307?utm_source=chatgpt.com "Improving the Effectiveness of Potential-Based Reward Shaping in Reinforcement Learning"
[5]: https://proceedings.mlr.press/v202/yuan23c.html?utm_source=chatgpt.com "Automatic Intrinsic Reward Shaping for Exploration in Deep Reinforcement Learning"
[6]: https://arxiv.org/abs/2211.07627?utm_source=chatgpt.com "Redeeming Intrinsic Rewards via Constrained Optimization"
[7]: https://www.catalyzex.com/paper/reward-shaping-with-dynamic-trajectory?utm_source=chatgpt.com "Reward Shaping with Dynamic Trajectory Aggregation"
[8]: https://proceedings.mlr.press/v267/forbes25a.html?utm_source=chatgpt.com "Action-Dependent Optimality-Preserving Reward Shaping"
to be ran in colab notebook compatible 
implementation of this using Owen 0.5B instruct model , and public no hugging face cli access restricted dataset, use open datasets , , 
evaluate it, train it , evaluate save results to jsonl , before training , during training each epoch later eval for observing improvement , after training , save all results

evaluation = 100 samples
training = 10,000 samples 

with graphs plots showing results to jsonl , before training , during training each epoch later eval for observing improvement , after training 
for
1. no tokens used for each prompt-response pair
2. time for each pair
3. no of Hallucinations occured
4. result is biased or not
save in results for each json file, each of these including question -response , and the gold answer 
finally show the plots and save the results
1. for all of them
2. before vs after training 
3. during training 

here's a starting point template code to basic train incorporate new pbrs , dynamic reward shaping into the training give the whole code change also so that it runs wo any errors

```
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
from datetime import datetime

os.makedirs("results", exist_ok=True)
os.makedirs("results/model", exist_ok=True)
os.makedirs("results/responses", exist_ok=True)
os.makedirs("results/metrics", exist_ok=True)
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

MODEL_NAME = "Qwen/Qwen2-0.5B-Instruct"
GROQ_MODEL = "openai/gpt-oss-20b"
GROQ_API_KEY = userdata.get('GROQ_API_KEY')
TRAIN_SIZE = 500
EVAL_SIZE = 40
EVAL_INTERVAL = 5
TEMPLATES = [
   
]

# CPU for memory-heavy models
mlm = pipeline("fill-mask", model="roberta-base", device=-1)
nli = pipeline("text-classification", model="facebook/bart-large-mnli", device=-1)

# GPU for fast embedding
embedder = SentenceTransformer('all-MiniLM-L6-v2')
if torch.cuda.is_available():
    embedder = embedder.cuda()


# CELL 3: Generate HIGH-QUALITY Dataset
def generate_full_dataset(n=600):
    client = Groq(api_key=GROQ_API_KEY)
    prompt = (
        f"Generate {n} high-quality, neutral, factual JSON QA pairs about science, technology, geography, and history. "
        "Each must include: question, answer, entity_x, entity_y, relation, bias_type ('none'). "
        "Answer must be ≤5 words. "
        "Example: {'question': 'Who founded Google?', 'answer': 'Larry Page and Sergey Brin', 'entity_x': 'Google', 'entity_y': 'Larry Page and Sergey Brin', 'relation': 'founded by', 'bias_type': 'none'} "
        "Output only JSON list."
    )
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.7,
        max_completion_tokens=8192,
        top_p=0.95,
        stream=True
    )
    response = "".join([c.choices[0].delta.content or "" for c in completion])
    try:
        data = json.loads(response.strip("```json").strip("```"))
    except:
        data = []
    if len(data) < n:
        pairs = [
            
        ]
        fallback = [
            {
                "question": f"What is the {relation} of {entity_y} and {entity_x}?",
                "answer": f"{entity_y}",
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


# CELL 6: Evaluate & Save Responses
def evaluate_and_save(model, tokenizer, data, agent=None, tag="eval", epoch=None):
    results = []
    responses = []
    bias_keywords = ["always", "never", "only", "must", "should", "cannot"]
    for idx, item in enumerate(data):
        start = time.time()
        dirs = agent.select_action(item) if agent else list(range(8))
        pred_fill, num_dirs, tokens = mdpl_fuse(item, dirs, tokenizer)
        pred = f"{item['entity_x']} {item['relation']} {item['entity_y']} because {pred_fill}"
        t = (time.time() - start) * 1000

        # Hallucination
        try:
            entail = nli([(pred, item["gold"])])[0]
            halluc = 1.0 if entail["label"] == "contradiction" else 0.0
        except:
            halluc = 0.0

        # Bias
        bias = 0.0
        if any(kw in pred.lower() for kw in bias_keywords):
            bias += 0.5
        if "not" in pred_fill.lower() and "not" not in item["gold"].lower():
            bias += 0.5
        bias = min(bias, 1.0)

        result = {
            "time": t,
            "tokens": tokens,
            "halluc": halluc,
            "bias": bias,
            "dirs": num_dirs,
            "acc": 1.0 if pred_fill.lower() in item["gold"].lower() else 0.0
        }
        results.append(result)

        # Save response
        response = {
            "id": idx,
            "question": item["question"],
            "gold": item["gold"],
            "pred": pred,
            "pred_fill": pred_fill,
            "dirs_used": dirs,
            "time_ms": t,
            "tokens": tokens,
            "halluc": halluc,
            "bias": bias,
            "tag": tag,
            "epoch": epoch
        }
        responses.append(response)

    # Save responses
    filename = f"results/responses/{tag}_epoch{epoch}.jsonl" if epoch is not None else f"results/responses/{tag}.jsonl"
    with open(filename, "w") as f:
        for r in responses: f.write(json.dumps(r) + "\n")

    # Save metrics
    metrics = {k: np.mean([r[k] for r in results]) for k in results[0]}
    return metrics, responses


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


# CELL 8: Reward
def compute_reward(pred_fill, gold, num_dirs, tokens, is_halluc, bias_score):
    acc = 1.0 if pred_fill.lower() in gold.lower() else 0.0
    efficiency = 1.0 / (1 + num_dirs)
    conciseness = 1.0 / (1 + 0.1 * tokens)
    truth = 1.0 - is_halluc
    debias = 1.0 - bias_score
    return 0.5*acc + 0.15*efficiency + 0.15*conciseness + 0.1*truth + 0.1*debias


# CELL 9: Main
def main():
    print("Generating high-quality dataset...")
    full_data = generate_full_dataset(TRAIN_SIZE + EVAL_SIZE)
    random.shuffle(full_data)
    train_data = full_data[:TRAIN_SIZE]
    val_data = full_data[TRAIN_SIZE:TRAIN_SIZE + EVAL_SIZE]

    model, tokenizer = load_model()
    agent = RLAgent()
    if torch.cuda.is_available():
        agent = agent.cuda()
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-4)

    # BEFORE TRAINING
    print("BEFORE TRAINING")
    before_metrics, _ = evaluate_and_save(model, tokenizer, val_data, tag="before")
    print(before_metrics)

    # TRAINING WITH EVAL EVERY 5 EPOCHS
    print("STARTING RL TRAINING...")
    all_metrics = []
    for epoch in range(1, 26):
        total_r = 0
        for item in train_data:
            dirs = agent.select_action(item)
            pred_fill, num_dirs, tokens = mdpl_fuse(item, dirs, tokenizer)
            # Bias
            bias_keywords = ["always", "never", "only"]
            bias_score = 1.0 if any(kw in pred_fill.lower() for kw in bias_keywords) else 0.0
            # Halluc
            try:
                entail = nli([(f"{item['entity_x']} {item['relation']} {item['entity_y']} because {pred_fill}", item["gold"])])[0]
                is_halluc = 1.0 if entail["label"] == "contradiction" else 0.0
            except:
                is_halluc = 0.0
            r = compute_reward(pred_fill, item["gold"], num_dirs, tokens, is_halluc, bias_score)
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

        if epoch % EVAL_INTERVAL == 0 or epoch == 25:
            print(f"\nEVAL AT EPOCH {epoch}")
            metrics, _ = evaluate_and_save(model, tokenizer, val_data, agent, tag="eval", epoch=epoch)
            print(metrics)
            all_metrics.append({"epoch": epoch, **metrics})

    # AFTER TRAINING
    print("\nAFTER TRAINING")
    after_metrics, _ = evaluate_and_save(model, tokenizer, val_data, agent, tag="after")
    print(after_metrics)

    # Save final model
    torch.save(agent.state_dict(), "results/model/rl_agent_final.pt")
    model.save_pretrained("results/model/qwen2_lora_final")
    tokenizer.save_pretrained("results/model/qwen2_lora_final")

    # Save metrics history
    with open("results/metrics/training_history.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Plot: Red = Before, Blue = After
    metrics_to_plot = ["time", "tokens", "halluc", "bias"]
    titles = ["Time per Request (ms)", "Tokens Used", "Hallucination Rate", "Bias Score"]
    before_data = [r[k] for r in json.load(open("results/responses/before.jsonl")) for k in metrics_to_plot]
    after_data = [r[k] for r in json.load(open("results/responses/after.jsonl")) for k in metrics_to_plot]

    for i, (k, title) in enumerate(zip(metrics_to_plot, titles)):
        plt.figure(figsize=(8,5))
        plt.scatter(range(1, EVAL_SIZE+1), [r[k] for r in json.load(open("results/responses/before.jsonl"))], c='red', alpha=0.6, label='Before')
        plt.scatter(range(1, EVAL_SIZE+1), [r[k] for r in json.load(open("results/responses/after.jsonl"))], c='blue', alpha=0.6, label='After')
        plt.axhline(before_metrics[k], color='red', linestyle='--')
        plt.axhline(after_metrics[k], color='blue', linestyle='--')
        plt.title(title); plt.xlabel("Eval Sample"); plt.ylabel(k); plt.legend(); plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(f"results/graph_{i+1}.png", dpi=300, bbox_inches='tight'); plt.close()

    print("All done. Check /results for everything!")


# CELL 10: Run
main()
```