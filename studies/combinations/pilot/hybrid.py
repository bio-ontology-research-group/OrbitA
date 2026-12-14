"""Orbit-condition the complete existing shared-sample IndeCateR NLL update.

Primary source: ML-KULeuven/catlog network.py::indecater_grads (returned branch).
Local reference: method/groupavg_rloo.py::indecater_loss.
For K worlds, act independently on each world (product group G**K).
Weight transformed batches by their joint probability, detach the weights,
and average -log(T) surrogates. This averages -H/T, NOT -E[H]/E[T].
Preserves the original denominator scale and clamp, including existing bias.
Finite M is identity plus iid uniform product-group draws, duplicates retained.
"""
import torch


def reward_table(w, y, V, reward_fn, dtype):
    B, K, n = w.shape
    out = []
    with torch.no_grad():
        for i in range(n):
            wi = w.unsqueeze(2).repeat(1, 1, V, 1)
            wi[..., i] = torch.arange(V, device=w.device)[None, None, :]
            out.append((reward_fn(wi).long() == y[:, None, None]).to(dtype))
    return torch.stack(out, dim=2)  # B,K,n,V


def hybrid_loss(p, y, K, M, reward_fn, *, w=None, permutations=None,
                linear=False, diagnostics=None):
    B, n, V = p.shape
    if w is None:
        w = torch.multinomial(p.detach().reshape(-1, V), K, replacement=True)
        w = w.reshape(B, n, K).transpose(1, 2)
    if permutations is None:
        # One shared pool across examples, independent permutation per sampled
        # world. Sharing randomness across examples does not change its marginal.
        permutations = torch.rand(M, K, V, device=p.device).argsort(-1)
        permutations[0] = torch.arange(V, device=p.device)
    M = len(permutations)
    # Appendix D. Evaluate all single-slot substitutions once and reuse them under inverse relabeling.
    table = reward_table(w, y, V, reward_fn, p.dtype)
    with torch.no_grad():
        inverse = permutations.argsort(-1)
        transformed = torch.gather(
            permutations[None].expand(B, -1, -1, -1), 3,
            w[:, None].expand(-1, M, -1, -1))  # B,M,K,n
        logp = p.detach().clamp_min(1e-12).log()
        batch_logq = torch.gather(
            logp[:, None, None].expand(-1, M, K, -1, -1), 4,
            transformed[..., None]).squeeze(-1).sum((-1, -2))
        # Appendix D. Normalize the joint belief of all K worlds over M draws for each example.
        weights = batch_logq.softmax(1)
        # r(g(w)[i<-c]) = r(w[i<-inverse(g)(c)]).
        rt = torch.gather(table[:, None].expand(-1, M, -1, -1, -1), 4,
                          inverse[None, :, :, None].expand(B, M, K, n, V))
        mean_table = rt.mean(2)
    # Appendix D. Marginalize substitutions before averaging the conditional losses.
    T = (p[:, None] * mean_table).sum((-1, -2))
    values = -T if linear else -T.clamp_min(1e-8).log()
    if diagnostics is not None:
        diagnostics.update(ess=float((1 / weights.square().sum(1)).mean()),
                           identity_weight=float(weights[:, 0].mean()),
                           clipped_fraction=float((T.detach() < 1e-8).float().mean()),
                           program_entries_per_instance=K*n*V)
    return (weights * values).sum(1).mean()
