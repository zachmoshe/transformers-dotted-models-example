import torch
from transformers import AutoConfig, AutoModel
from model.my_model import MyModel
from model.my_configuration import MyConfig


config = MyConfig(size=256)
model = MyModel(config)

print(model)

model.save_pretrained("./saved_model_v1.0")
print("model saved.", flush=True)
input = torch.arange(256, dtype=torch.float32).unsqueeze(0)
print(model(input))
