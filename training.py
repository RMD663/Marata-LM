import csv
import torch
import torch.nn as nn

def generate_text_greedy(model, idx, max_new_tokens, context_size):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        next_idx = torch.argmax(probas, dim=-1, keepdim=True)
        idx = torch.cat((idx, next_idx), dim=-1)
    return idx


def evaluate_loader_loss(data_loader, model, device):
    total_loss = 0.0
    if len(data_loader) == 0:
        return 0.0
    for inputs, targets in data_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        with torch.no_grad():
            logits = model(inputs)
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
        total_loss += loss.item()
    return total_loss / len(data_loader)


def train_gpt(model, train_loader, val_loader, optimizer, device, num_epochs,
              eval_freq, start_context, tokenizer, metrics_filename="training_metrics.csv"):
    
    history = []
    
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)
            
            logits = model(input_batch)
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), target_batch.flatten())
            loss.backward()
            optimizer.step()
            
        if epoch % eval_freq == 0:
            model.eval()
            train_loss = evaluate_loader_loss(train_loader, model, device)
            val_loss = evaluate_loader_loss(val_loader, model, device)
            
            history.append({
                "epoch": epoch + 1,
                "train_loss": round(train_loss, 4),
                "val_loss": round(val_loss, 4)
            })
            
            print(f"Epoch {epoch+1}/{num_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            
            print("Live generation:")
            context_tensor = torch.tensor(tokenizer.encode(start_context)).unsqueeze(0).to(device)
            out_ids = generate_text_greedy(
                model, context_tensor, max_new_tokens=10, context_size=input_batch.shape[1]
            )
            print(f" > {tokenizer.decode(out_ids.squeeze().tolist())}\n")

    print(f"Saving training metrics to {metrics_filename}...")
    with open(metrics_filename, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "train_loss", "val_loss"])
        writer.writeheader()
        writer.writerows(history)
    print("Metrics saved successfully.")