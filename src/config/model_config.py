from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class ModelConfig:
    model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    chat: bool = True
    device: str = "cpu"
    dtype: torch.dtype = torch.float32