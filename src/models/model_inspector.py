import torch
from transformers import AutoModelForCausalLM

class ModelInspector:
    def __init__(
        self
    ):
        pass

    def inspect_model(
        self,
        model: AutoModelForCausalLM
    ) -> dict:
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