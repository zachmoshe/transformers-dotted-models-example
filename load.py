import torch 
from transformers import AutoModel

model = AutoModel.from_pretrained("./saved_model_v1.0", trust_remote_code=True)
print(model)

input = torch.arange(256, dtype=torch.float32).unsqueeze(0)
print(model(input))


