"""Matching S_A × S_(V-A) wrapper; does not change the checked NLL averaging."""
import torch
from hybrid import hybrid_loss


def subgroup_permutations(M,K,V,A,device):
    assert 0<A<V
    first=torch.rand(M,K,A,device=device).argsort(-1)
    second=A+torch.rand(M,K,V-A,device=device).argsort(-1)
    # Appendix D, terminal connectivity. Combine independent permutations of the two vertex classes.
    perms=torch.cat([first,second],dim=-1)
    perms[0]=torch.arange(V,device=device)
    return perms


def hybrid_subgroup_loss(p,y,K,M,reward_fn,A,*,diagnostics=None):
    B,n,V=p.shape
    w=torch.multinomial(p.detach().reshape(-1,V),K,replacement=True)
    w=w.reshape(B,n,K).transpose(1,2)
    permutations=subgroup_permutations(M,K,V,A,p.device)
    return hybrid_loss(p,y,K,M,reward_fn,w=w,permutations=permutations,
                       diagnostics=diagnostics)
