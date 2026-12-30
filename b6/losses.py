"""Mean-preserving confidence shrinkage; a local study variant, not original DFT."""
import torch
from trl.trainer.utils import selective_log_softmax


def token_terms(outputs, labels, lam):
    # Match TRL 0.25.1 exactly: logits at position t predict label[t+1].
    targets = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    mask = targets != -100
    counts = mask.sum(dim=-1, keepdim=True)
    if torch.any(counts == 0):
        raise ValueError('A sequence contains no supervised completion tokens')
    safe = targets.masked_fill(~mask, 0)
    logp = selective_log_softmax(outputs.logits, safe)
    p = logp.exp().detach()
    mu = (p * mask).sum(dim=-1, keepdim=True) / counts
    weight = ((1-lam) * p + lam * mu).detach()
    return logp, mask, weight, mu


def make_loss(lam, diagnostics=None):
    if not 0 <= lam <= 1:
        raise ValueError('lambda must be in [0,1]')
    def loss(outputs, labels, num_items_in_batch=None):
        logp, mask, weight, mu = token_terms(outputs, labels, lam)
        denominator = mask.sum() if num_items_in_batch is None else num_items_in_batch
        if torch.as_tensor(denominator).item() <= 0:
            raise ValueError('No supervised tokens in accumulated update')
        if diagnostics is not None:
            with torch.no_grad():
                diagnostics.append({'nll':float((-logp[mask]).mean()),
                                    'weight_mean':float(weight[mask].mean()),
                                    'weight_min':float(weight[mask].min()),
                                    'weight_max':float(weight[mask].max())})
        return -(weight * logp * mask).sum() / denominator
    return loss
