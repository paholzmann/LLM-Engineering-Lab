from dataclasses import dataclass
import torch

@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    chat: bool
    device: str = "cpu"
    dtype: torch.dtype = torch.float32