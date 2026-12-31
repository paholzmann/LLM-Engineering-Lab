import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

class ModelLoader:
    def __init__(
        self
    ):
        pass

    def load_model(
        self,
        config
    ) -> AutoModelForCausalLM:
        model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            dtype=config.dtype
        )
        model.eval()
        return model

    def load_tokenizer(
        self,
        config
    ) -> AutoTokenizer:
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id
        )
        return tokenizer