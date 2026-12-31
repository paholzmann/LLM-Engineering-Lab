import torch
from transformers import AutoModelForCausalLM

class ModelLoader:
    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    ):
        self.model_id = model_id

    def load_model(
        self
    ):
        model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            dtype=torch.float32
        )
        return model

    def inspect_model(
        self,
        model: AutoModelForCausalLM
    ):
        config = model.config
        return {
            "Architecture": config.architectures,
            "Model Type": config.model_type,
            "Parameters": sum(p.numel() for p in model.parameters()),
            "Hidden Size": config.hidden_size,
            "Layers": config.num_hidden_layers,
            "Heads": config.num_attention_heads,
            "Vocab Size": config.vocab_size,
            "Context": config.max_position_embeddings
        }


model_loader = ModelLoader()
model = model_loader.load_model()
config = model_loader.inspect_model(model)
print(config)