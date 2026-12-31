import torch
from src.models.model_loader import ModelLoader
from transformers import AutoModelForCausalLM

class GenerationEngine:
    def __init__(
        self,
        model_config,
        inference_config
    ):
        self.inference_config = inference_config
        self.model = ModelLoader().load_model(
            model_config
        )
        self.tokenizer = ModelLoader().load_tokenizer(
            model_config
        )

    def prepare_inputs(
        self,
        prompt: str,
        system = None
    ):
        if system is None:
            messages = [
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        else:
            messages = [
                {
                    "role": "system",
                    "content": system
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        )
        return inputs

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        system = None
    ):
        inputs = self.prepare_inputs(
            prompt,
            system
        )
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=self.inference_config.max_new_tokens,
            do_sample=self.inference_config.do_sample,
            num_beams=self.inference_config.num_beams
        )
        input_length = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0, input_length:]
        response = self.tokenizer.decode(
            generated_ids,
            skip_special_tokens=True
        )
        return response