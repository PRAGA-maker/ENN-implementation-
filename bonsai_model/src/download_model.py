import os
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "deepgrove/Bonsai"
model_dir = "bonsai_modelfiles"

os.makedirs(model_dir, exist_ok=True)

local_repo_dir = snapshot_download(
    repo_id=model_id,
    local_dir=model_dir,          
    local_dir_use_symlinks=False
)

print(f"Snapshot downloaded to: {local_repo_dir}")

tokenizer = AutoTokenizer.from_pretrained(local_repo_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(local_repo_dir, trust_remote_code=True)

text = "What is the capital of France?"
inputs = tokenizer(text, return_tensors="pt")
outputs = model.generate(**inputs, max_new_tokens=32)
print("Generated response:")
print(tokenizer.decode(outputs[0], skip_special_tokens=False))