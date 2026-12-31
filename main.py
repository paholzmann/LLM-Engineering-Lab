import torch
from src.config.model_config import ModelConfig
from src.config.inference_config import InferenceConfig
from src.models.model_loader import ModelLoader
from src.models.model_inspector import ModelInspector

from src.models.model_generator import GenerationEngine

BASE = ModelConfig(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    chat=True,
    device="cpu",
    dtype=torch.float32
)


PRECISE = InferenceConfig(
    max_new_tokens=128,
    do_sample=False
)

model = ModelLoader().load_model(
    config=BASE
)

tokenizer = ModelLoader().load_tokenizer(
    config=BASE
)

inspection = ModelInspector().inspect_model(
    model=model
)


response = GenerationEngine(
    model_config=BASE,
    inference_config=PRECISE
).generate(
    prompt="What does AI stand for?",
    system="You are an AI Engineering expert."
)

print(response)