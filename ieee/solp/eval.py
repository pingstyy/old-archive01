# --- Replace SMP Unet with your VanillaUNet class ---
# (Assuming VanillaUNet, load_model_for_inference already defined in your notebook)

# Function to load your custom VanillaUNet
def load_custom_model(model_path, device):
    try:
        model, device = load_model_for_inference(model_path, device=device)
    except Exception as e:
        print(f"Error loading {model_path}: {e}")
        return None
    return model

# Evaluation function stays the same
def evaluate_model(model, data_loader, device):
    model.eval()
    criterion = nn.BCELoss()
    val_loss, tp, fp, fn, tn = 0, 0, 0, 0, 0
    total_pixels = 0

    with torch.no_grad():
        for imgs, lbls in tqdm(data_loader, desc="Evaluating"):
            imgs, lbls = imgs.to(device), lbls.to(device)
            preds_prob = model(imgs)
            val_loss += criterion(preds_prob, lbls).item()

            preds = (preds_prob > 0.5).float()
            total_pixels += lbls.numel()
            tp += ((preds == 1) & (lbls == 1)).sum().item()
            fp += ((preds == 1) & (lbls == 0)).sum().item()
            fn += ((preds == 0) & (lbls == 1)).sum().item()
            tn += ((preds == 0) & (lbls == 0)).sum().item()

    val_loss /= len(data_loader) if len(data_loader) > 0 else 1
    accuracy = (tp + tn) / total_pixels if total_pixels > 0 else 0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) + 1e-6)
    mcc = (tp * tn - fp * fn) / denom if denom != 0 else 0

    return {
        'val_loss': val_loss,
        'accuracy': accuracy,
        'mcc': mcc,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

# --- Main evaluation ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
results = []

for model_name, model_path in MODEL_FILES.items():
    print(f"Evaluating {model_name}...")
    model = load_custom_model(model_path, device)
    if model is None:
        print(f"Skipping {model_name} due to loading error")
        continue
    metrics = evaluate_model(model, val_dl, device)
    metrics['model'] = model_name
    results.append(metrics)

# Save + display results
df = pd.DataFrame(results)
df = df[['model', 'val_loss', 'accuracy', 'mcc', 'precision', 'recall', 'f1']]
df = df.round(4)
print("\nModel Evaluation Results:")
print(df)

df.to_csv('/content/l1_custom_unet_evaluation_results.csv', index=False)
print("\nResults saved to /content/l1_custom_unet_evaluation_results.csv")