import torch.nn as nn
from transformers import PreTrainedModel
from .my_configuration import MyConfig
from .another_module import create_super_module


class MyModel(PreTrainedModel):
    config_class = MyConfig
    
    def __init__(self, config: MyConfig):
        super().__init__(config)
        self.linear = create_super_module(config.size)
        
    def forward(self, input, **kwargs):
        return self.linear(input)