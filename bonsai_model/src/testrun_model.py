import os
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, AutoModelForCausalLM
import time

local_repo_dir = "bonsai_modelfiles"

tokenizer = AutoTokenizer.from_pretrained(local_repo_dir, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(local_repo_dir, trust_remote_code=True)

text = "What is the capital of France?"
inputs = tokenizer(text, return_tensors="pt")

# Start timing
start_time = time.time()

outputs = model.generate(**inputs, max_new_tokens=32)

# End timing
end_time = time.time()
generation_time = end_time - start_time

print("Generated response:")
print(tokenizer.decode(outputs[0], skip_special_tokens=False))
print(f"\nGeneration time: {generation_time:.2f} seconds")