import tiktoken
import torch
from dataset import build_dataloader
from model import GPTModel
from training import train_gpt

if __name__ == "__main__":
    GPT_CONFIG = {
        "vocab_size": 50257,
        "context_length": 256,
        "emb_dim": 64,
        "n_layers": 4,
        "num_heads": 4,
        "dropout": 0.1,
        "qkv_bias": False
    }

    device = torch.device("cpu")
    torch.set_num_threads(8)
    print(f"Running on device: {device} (Multi-thread Optimized)")

    file_path = "shrek.txt" 
    
    try:
        print(f"Reading text from '{file_path}'...")
        with open(file_path, "r", encoding="utf-8") as file:
            input_text = file.read()
        print(f"Successfully loaded! Total characters: {len(input_text)}")
    except FileNotFoundError:
        print(f"\n[ERROR] O arquivo '{file_path}' não foi encontrado.")
        print("Verifique se o nome está correto e se ele está na mesma pasta que este script.")
        exit()

    
    tokenizer = tiktoken.get_encoding("gpt2")
    
    split_idx = int(len(input_text) * 0.8)
    train_text = input_text[:split_idx]
    val_text = input_text[split_idx:]
    
    train_loader = build_dataloader(train_text, batch_size=4, max_length=128, stride=64, shuffle=True)
    val_loader = build_dataloader(val_text, batch_size=4, max_length=64, stride=32, shuffle=False)

    torch.manual_seed(123)
    gpt_model = GPTModel(GPT_CONFIG).to(device)
    optimizer = torch.optim.AdamW(gpt_model.parameters(), lr=0.0005, weight_decay=0.1)

    print("\nStarting Training on custom text...\n")
    train_gpt(
        model=gpt_model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=50,                 
        eval_freq=2,
        start_context="SHREK:",       
        tokenizer=tokenizer,
        metrics_filename="shrek_training_log.csv"
    )

    model_filename = "gpt_shrek_weights.pth"
    print(f"\nSaving model weights to {model_filename}...")
    torch.save(gpt_model.state_dict(), model_filename)
    print("Model weights saved successfully.")