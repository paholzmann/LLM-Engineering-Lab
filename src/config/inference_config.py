from dataclasses import dataclass


@dataclass(frozen=True)
class InferenceConfig:
    max_new_tokens: int = 128
    do_sample: bool = False
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    num_beams: int = 1
    use_cache: bool = True