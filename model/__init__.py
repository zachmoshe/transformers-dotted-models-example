from .my_configuration import MyConfig
from .my_model import MyModel

# Register the custom classes with Hugging Face's auto classes
from transformers import AutoConfig, AutoModel

# This allows the custom classes to be found by the auto classes
AutoConfig.register("my_model", MyConfig)
AutoModel.register(MyConfig, MyModel)
MyConfig.register_for_auto_class()
MyModel.register_for_auto_class("AutoModel")

__all__ = ["MyConfig", "MyModel"]
