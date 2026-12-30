"""B4: within-answer, equal-multiset permutation of detached DFT weights.

One fixed pseudorandom schedule per training seed. No global torch RNG is used.
"""
import hashlib
import os
import struct
import torch
from losses import token_terms  # read-only, checksum-verified B6 parent implementation

_UPDATE = 0
_CACHE = {}


def set_update(step):
    global _UPDATE
    step = int(step)
    if step < 0:
        raise ValueError('Negative optimizer update')
    if step != _UPDATE:
        _CACHE.clear()
    _UPDATE = step


def permutation(token_ids, seed, step):
    """Return a CPU permutation determined by seed/update/target IDs, not global RNG."""
    if len(token_ids) < 2:
        return torch.arange(len(token_ids), dtype=torch.long)
    payload = struct.pack('<' + 'q' * len(token_ids), *token_ids)
    answer_digest = hashlib.sha256(payload).hexdigest()
    key = (seed, step, answer_digest)
    if key not in _CACHE:
        digest = hashlib.sha256(f'B6-B4-shuffle-v1/{seed}/{step}/{answer_digest}'.encode()).digest()
        derived_seed = int.from_bytes(digest[:8], 'big') & ((1 << 63) - 1)
        generator = torch.Generator(device='cpu')
        generator.manual_seed(derived_seed)
        _CACHE[key] = torch.randperm(len(token_ids), generator=generator, device='cpu')
    return _CACHE[key]


def shuffled_terms(outputs, labels, seed, step):
    logp, mask, original, mu = token_terms(outputs, labels, 0.)
    shifted = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
    weight = torch.zeros_like(original)
    fixed = 0
    total = 0
    for row in range(mask.shape[0]):
        positions = mask[row].nonzero(as_tuple=True)[0]
        ids = shifted[row, positions].detach().cpu().tolist()
        order = permutation(ids, seed, step)
        weight[row, positions] = original[row, positions][order.to(original.device)]
        fixed += int((order == torch.arange(len(order))).sum())
        total += len(order)
    return logp, mask, weight.detach(), original, fixed / total


def make_loss(lam=0., diagnostics=None, *, seed=None):
    if lam != 0.:
        raise ValueError('B4 has no lambda search; use lambda=0 marker only')
    seed = int(os.environ['B4_TRAIN_SEED']) if seed is None else int(seed)
    if seed not in [42, 43]:
        raise ValueError('Only the pre-registered paired seeds 42 and 43 are allowed')
    def loss(outputs, labels, num_items_in_batch=None):
        logp, mask, weight, original, fixed_fraction = shuffled_terms(outputs, labels, seed, _UPDATE)
        denominator = mask.sum() if num_items_in_batch is None else num_items_in_batch
        if torch.as_tensor(denominator).item() <= 0:
            raise ValueError('No accumulated supervised tokens')
        if diagnostics is not None:
            with torch.no_grad():
                # Statistics use fp32 for auditing only, without changing the loss path.
                w, p = weight[mask].float(), original[mask].float()
                error = float((w.mean() - p.mean()).abs())
                if error > 2e-6:
                    raise ValueError('Permutation did not preserve mean weight')
                diagnostics.append(dict(nll=float((-logp[mask]).mean()),
                    weight_mean=float(w.mean()), weight_min=float(w.min()), weight_max=float(w.max()),
                    weight_variance=float(w.var(unbiased=False)),
                    mean_preservation_error=error, fixed_point_fraction=fixed_fraction))
        return -(weight * logp * mask).sum() / denominator
    return loss
