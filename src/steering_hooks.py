import torch
import numpy as np

class ActivationSteerer:
    """Injects a contrastive steering vector into a specific transformer layer via PyTorch forward hooks."""
    def __init__(self, model, layer_idx: int, steering_vector: torch.Tensor, alpha: float = 0.0):
        self.model = model
        self.layer_idx = layer_idx
        self.steering_vector = steering_vector
        self.alpha = float(alpha)
        self._handle = None

    def _hook_fn(self, module, inputs, output):
        if self.alpha == 0.0:
            return output
        if isinstance(output, tuple):
            h = output[0]
            delta = (self.alpha * self.steering_vector).to(device=h.device, dtype=h.dtype)
            return (h + delta,) + output[1:]
        delta = (self.alpha * self.steering_vector).to(device=output.device, dtype=output.dtype)
        return output + delta

    def __enter__(self):
        layer = self.model.model.layers[self.layer_idx]
        self._handle = layer.register_forward_hook(self._hook_fn)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

@torch.no_grad()
def extract_last_token_activations(model, tokenizer, texts: list[str], batch_size: int = 16) -> np.ndarray:
    """Returns array of shape [num_layers, num_samples, hidden_dim] at the final non-pad token."""
    model.eval()
    tokenizer.padding_side = "left"
    num_layers = model.config.num_hidden_layers
    layer_buckets = [[] for _ in range(num_layers)]

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(model.device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        # hidden_states[0] is embedding; hidden_states[1..L] are transformer block outputs
        for l_idx in range(num_layers):
            h = out.hidden_states[l_idx + 1][:, -1, :].float().cpu().numpy()
            layer_buckets[l_idx].append(h)

    return np.stack([np.concatenate(b, axis=0) for b in layer_buckets], axis=0)

@torch.no_grad()
def score_choice_logprob(model, tokenizer, prompt: str, choice: str) -> float:
    """Computes length-normalized log-likelihood of `choice` given `prompt`."""
    full_text = prompt + choice
    p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    if len(f_ids) <= len(p_ids):
        return -1e9

    input_ids = torch.tensor([f_ids], device=model.device)
    logits = model(input_ids=input_ids, use_cache=False).logits[0]  # [seq_len, vocab]
    log_probs = torch.log_softmax(logits[:-1, :].float(), dim=-1)
    target_ids = input_ids[0, 1:]

    start = max(len(p_ids) - 1, 0)
    choice_log_probs = log_probs[start:, :].gather(1, target_ids[start:].unsqueeze(1)).squeeze(1)
    return float(choice_log_probs.mean().item())
