import tiktoken
import torch
import torch.nn as nn
from model import GPTModel

def generate_text_chat(model, idx, max_new_tokens, context_size, temperature=0.7, top_k=50):
    model.eval()
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        
        logits = logits[:, -1, :]
        
        if temperature > 0.0:
            logits = logits / temperature
            
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
                
            probas = torch.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probas, num_samples=1)
        else:
            next_idx = torch.argmax(torch.softmax(logits, dim=-1), dim=-1, keepdim=True)
            
        idx = torch.cat((idx, next_idx), dim=-1)
    return idx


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
    print(f"Loading chat session on: {device}")

    model_filename = "gpt_shrek_weights.pth"
    gpt_model = GPTModel(GPT_CONFIG).to(device)
    
    try:
        gpt_model.load_state_dict(torch.load(model_filename, map_location=device))
        print(f"Weights from '{model_filename}' loaded successfully!")
    except FileNotFoundError:
        print(f"\n[ERROR] Arquivo '{model_filename}' não encontrado.")
        print("Treine o modelo primeiro executando o 'main.py' para gerar os pesos.")
        exit()

    tokenizer = tiktoken.get_encoding("gpt2")
    
    print("\n" + "="*50)
    print("      TALKING WITH SHREK-GPT (Type 'quit' to exit)")
    print("="*50 + "\n")
    

    while True:
        user_input = input("You: ")
        if user_input.strip().lower() == "quit":
            print("Bye!")
            break
            
        if not user_input.strip():
            continue
            

        context_tensor = torch.tensor(tokenizer.encode(user_input)).unsqueeze(0).to(device)
        

        out_ids = generate_text_chat(
            model=gpt_model,
            idx=context_tensor,
            max_new_tokens=40,       
            context_size=64,       
            temperature=0.2,   
            top_k=5
        )
        
        full_response = tokenizer.decode(out_ids.squeeze().tolist())
        
        model_reply = full_response[len(user_input):]
        
        print(f"AI:{model_reply}\n")