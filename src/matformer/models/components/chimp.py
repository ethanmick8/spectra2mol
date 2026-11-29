"""
Imported on Thu Feb  19 11:23:00 2026

@author: mig5g
"""

# Code adapted from original author

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

# Convert decimal to binary string
def sources_and_subsets_nodes(N):
    str1 = "{0:{fill}"+str(N)+"b}"
    a = []
    for i in range(1,2**N):
        a.append(str1.format(i, fill='0'))

    sourcesInNode = []
    sourcesNotInNode = []
    subset = []
    sourceList = list(range(N))
    # find subset nodes of a node
    def node_subset(node, sourcesInNodes):
        return [node - 2**(i) for i in sourcesInNodes]
    
    # convert binary encoded string to integer list
    def string_to_integer_array(s, ch):
        N = len(s) 
        return [(N - i - 1) for i, ltr in enumerate(s) if ltr == ch]
    
    for j in range(len(a)):
        # index from right to left
        idxLR = string_to_integer_array(a[j],'1')
        sourcesInNode.append(idxLR)  
        sourcesNotInNode.append(list(set(sourceList) - set(idxLR)))
        subset.append(node_subset(j,idxLR))

    return sourcesInNode, subset

def subset_to_indices(indices):
    return [i for i in indices]

class Choquet_integral(nn.Module):
    
    def __init__(self, N_in, N_out):
        super(Choquet_integral,self).__init__()
        self.N_in = N_in
        self.N_out = N_out
        self.nVars = 2**self.N_in - 2
        
        # The FM is initialized with mean
        dummy = (1./self.N_in) * torch.ones((self.nVars, self.N_out), requires_grad=True)
#        self.vars = torch.nn.Parameter( torch.Tensor(self.nVars,N_out))
        self.vars = nn.Parameter(dummy)
        
        # following function uses numpy vs pytorch
        self.sourcesInNode, self.subset = sources_and_subsets_nodes(self.N_in)
        
        self.sourcesInNode = [torch.tensor(x) for x in self.sourcesInNode]
        self.subset = [torch.tensor(x) for x in self.subset]
        
    def forward(self,inputs):    
        self.FM = self.chi_nn_vars(self.vars) # [nVars+1, N_out]
    
        # sort inputs: [M, K]
        sortInputs, sortInd = torch.sort(inputs, dim=1, descending=True)
        M, K = inputs.size()
        
        # ChI differences (h_i - h_{i+1})
        # append a zero column to handle the subtraction for the last element
        padded_sort = torch.cat((sortInputs, torch.zeros(M, 1, device=inputs.device)), dim=1)
        diffs = padded_sort[:, :-1] - padded_sort[:, 1:] # [M, K]

        # find active fuzzy measure indices
        # The binary index is the cumulative sum of 2^sortInd
        # Example: if sortInd is [2, 0, 1], out becomes [2^2, 2^2+2^0, 2^2+2^0+2^1]
        powers = torch.pow(2, sortInd)
        out = torch.cumsum(powers, dim=1) - 1 # [M, K]
        
        # vectorized
        # reshape out to gather FM values: [M * K, N_out]
        flat_out = out.view(-1)
        selected_FM = self.FM[flat_out] # [M*K, N_out]
        selected_FM = selected_FM.view(M, K, self.N_out)
        
        # multiply the diffs (h_i - h_{i+1}) by the selected FM values
        # diffs: [M, K, 1], selected_FM: [M, K, N_out]
        ChI = torch.sum(diffs.unsqueeze(-1) * selected_FM, dim=1)
        
        return ChI
    
    # Converts NN-vars to FM vars
    def chi_nn_vars(self, chi_vars):
#        nVars,_ = chi_vars.size()
        chi_vars = torch.abs(chi_vars)
        #        nInputs = inputs.get_shape().as_list()[1]
        
        FM = chi_vars[None, 0,:]
        for i in range(1,self.nVars):
            indices = subset_to_indices(self.subset[i])
            if (len(indices) == 1):
                FM = torch.cat((FM,chi_vars[None,i,:]),0)
            else:
                #         ss=tf.gather_nd(variables, [[1],[2]])
                maxVal,_ = torch.max(FM[indices,:],0)
                temp = torch.add(maxVal,chi_vars[i,:])
                FM = torch.cat((FM,temp[None,:]),0)
              
        FM = torch.cat([FM, torch.ones((1,self.N_out), device=FM.device)],0)
        FM = torch.min(FM, torch.ones(1, device=FM.device))  
        
        return FM
   
# -----------------------------------------------------------------------
# Batched variant
# -----------------------------------------------------------------------   
    
class Batched_Choquet_Integral(nn.Module):
    def __init__(self, N_in, num_groups, N_out=1):
        super().__init__()
        self.N_in = N_in
        self.N_out = N_out
        self.num_groups = num_groups
        self.nVars = 2**self.N_in - 2
        
        # Initialize dummy vars across all groups simultaneously
        # Shape: [num_groups, nVars, N_out]
        dummy = (1./self.N_in) * torch.ones(
            (self.num_groups, self.nVars, self.N_out), 
            requires_grad=True
        )
        self.vars = nn.Parameter(dummy)
        
        self.sourcesInNode, self.subset = sources_and_subsets_nodes(self.N_in)
        
        # python lists of indices for fast list comps
        self.subset = [subset_to_indices(x) for x in self.subset]

    def chi_nn_vars(self, chi_vars):
        """
        Batched conversion of NN-vars to FM vars. 
        Computes the monotonic fuzzy measure for ALL groups simultaneously.
        """
        chi_vars = torch.abs(chi_vars) # [G, nVars, N_out]
        
        # append to a list and stack once
        FM_list = [chi_vars[:, 0, :]] 
        
        for i in range(1, self.nVars):
            indices = self.subset[i]
            if len(indices) == 1:
                FM_list.append(chi_vars[:, i, :])
            else:
                # Gather the previously computed tensors from the list
                subset_tensors = [FM_list[idx] for idx in indices]
                # Stack to [len(indices), G, N_out]
                subset_stack = torch.stack(subset_tensors, dim=0)
                # Max across the subset conditions, retaining G dimension
                maxVal, _ = torch.max(subset_stack, dim=0) # [G, N_out]
                FM_list.append(maxVal + chi_vars[:, i, :])
                
        # Stack the final list: [G, nVars, N_out]
        FM = torch.stack(FM_list, dim=1)
        
        # Append the upper boundary (1.0) and clamp
        ones = torch.ones((self.num_groups, 1, self.N_out), device=FM.device, dtype=FM.dtype)
        FM = torch.cat([FM, ones], dim=1)           # [G, nVars+1, N_out]
        FM = torch.clamp(FM, max=1.0)
        
        return FM

    def forward(self, inputs):    
        """
        inputs expected shape: [N, G, width, K]
        where N = batch * seq_len, G = num_groups, K = N_in (num_experts)
        """
        self.FM = self.chi_nn_vars(self.vars) # [G, 2^K - 1, N_out]
        
        # Sort inputs along the expert dimension: [N, G, width, K]
        sortInputs, sortInd = torch.sort(inputs, dim=-1, descending=True)
        
        # ChI differences (h_i - h_{i+1})
        padded_sort = torch.cat(
            [sortInputs, torch.zeros_like(sortInputs[..., :1])], 
            dim=-1
        )
        diffs = padded_sort[..., :-1] - padded_sort[..., 1:] # [N, G, width, K]

        # Find active fuzzy measure indices via cumulative sum of powers of 2
        powers = torch.pow(2, sortInd)
        out = torch.cumsum(powers, dim=-1) - 1 # [N, G, width, K]
        
        # Vectorized gather across all groups
        # Drop N_out dim if it's 1: [G, 2^K]
        FM_squeeze = self.FM.squeeze(-1) 
        
        # To gather cleanly across groups, we offset the indices by group
        # out has values in [0, 2^K - 1]. 
        num_fm_elements = FM_squeeze.size(1) 
        offsets = torch.arange(self.num_groups, device=inputs.device) * num_fm_elements
        
        flat_indices = out + offsets.view(1, self.num_groups, 1, 1)
        
        # Flatten FM to 1D and index directly
        selected_FM = FM_squeeze.view(-1)[flat_indices] # [N, G, width, K]
        
        # Multiply diffs by the selected FM values and sum over experts
        ChI = torch.sum(diffs * selected_FM, dim=-1) # [N, G, width]
        
        return ChI
    
# -----------------------------------------------------------------------
# Batched + 2-additive
# -----------------------------------------------------------------------  

class Batched_2Additive_Choquet(nn.Module):
    """Grouped 2-additive Choquet integral in Möbius form.

    For K criteria with inputs h_1..h_K (one value per criterion, NOT sorted):

        C(h) = sum_k m_k h_k + sum_{k<l} m_kl min(h_k, h_l)

    where (m_k, m_kl) are the Möbius coefficients of a 2-additive fuzzy measure.
    Because the inputs are left in criterion order, each min() is a genuine
    piecewise-linear interaction term; applying Möbius coefficients to inputs that
    were first sorted by their own values would collapse every pair term to a
    linear rank weight (an OWA). Over real-valued (possibly negative) inputs this
    is the asymmetric Choquet integral: C(h + c) = C(h) + c * mu(N).

    What a "criterion" is belongs to the caller: induced rank slots (inputs
    ordered by an order-inducing variable such as output norm or gate confidence)
    or fixed source identities (named experts / encoder layers).

    Capacity constraints (per group): singletons v_k = softplus(raw_v_k) +
    sum_l relu(-w_kl) guarantee monotonicity (sufficient condition for a
    2-additive measure), and all coefficients are divided by mu(N) so mu(N) = 1.

    Args:
        N_in: number of criteria K.
        num_groups: G feature groups, each with its own measure.
        additive: if True, no pair terms (an additive / weighted-mean control).
        init: "random" (randn / sqrt(K) raw parameters) or "additive"
              (uniform singletons 1/K, zero interactions).
    """
    def __init__(self, N_in, num_groups, additive: bool = False, init: str = "random"):
        super().__init__()
        self.K = N_in
        self.G = num_groups
        self.additive = additive

        if init == "random":
            raw_v = torch.randn(self.G, self.K) / math.sqrt(self.K)
            raw_w = torch.randn(self.G, self.K, self.K) / math.sqrt(self.K)
        elif init == "additive":
            raw_v = torch.zeros(self.G, self.K)
            raw_w = torch.zeros(self.G, self.K, self.K)
        else:
            raise ValueError(f"unknown Choquet init {init!r}; expected 'random' or 'additive'")

        # Base singleton weights
        self.raw_v = nn.Parameter(raw_v)
        # Pairwise interaction weights (symmetrised, upper triangle used)
        self.raw_w = None if additive else nn.Parameter(raw_w)

        # Pre-compute indices for the strictly upper triangular pairs (i < j)
        i_idx, j_idx = torch.triu_indices(self.K, self.K, offset=1)
        self.register_buffer('i_idx', i_idx)
        self.register_buffer('j_idx', j_idx)

    def get_mobius_capacities(self):
        """Monotone, normalised Möbius coefficients from the unconstrained parameters.

        Returns (v_norm [G, K], W_pairs_norm [G, K*(K-1)/2]).
        """
        base_v = F.softplus(self.raw_v)  # strictly positive baseline
        if self.additive:
            v_norm = base_v / base_v.sum(dim=1, keepdim=True)
            return v_norm, base_v.new_zeros(self.G, self.i_idx.numel())

        # 1. Enforce symmetry and zero-diagonal on pairwise weights W
        mask = 1.0 - torch.eye(self.K, device=self.raw_w.device).unsqueeze(0)
        W = self.raw_w * mask
        W = (W + W.transpose(1, 2)) / 2  # [G, K, K]
        W_pairs = W[:, self.i_idx, self.j_idx]  # [G, Num_Pairs]

        # 2. Monotonicity: adding criterion k must never decrease capacity. A sufficient
        # condition is v_k >= sum_{j != k} max(0, -w_kj); add that margin to v.
        v = base_v + F.relu(-W).sum(dim=2)  # [G, K]

        # 3. Normalise so the total capacity mu(N) = sum v + sum w = 1
        total_capacity = v.sum(dim=1) + W_pairs.sum(dim=1)  # [G]
        v_norm = v / total_capacity.unsqueeze(-1)
        W_pairs_norm = W_pairs / total_capacity.unsqueeze(-1)
        return v_norm, W_pairs_norm

    def measure(self) -> torch.Tensor:
        """Capacity mu(A) of every subset A (bitmask index), shape [G, 2^K].

        mu(A) = sum_{k in A} m_k + sum_{k<l in A} m_kl. For inspection and tests only
        (exponential in K).
        """
        v, w = self.get_mobius_capacities()
        masks = torch.arange(2 ** self.K, device=v.device)
        member = ((masks.unsqueeze(1) >> torch.arange(self.K, device=v.device)) & 1).to(v.dtype)  # [2^K, K]
        pair_member = member[:, self.i_idx] * member[:, self.j_idx]                               # [2^K, P]
        return v @ member.T + w @ pair_member.T

    def regularization_loss(self) -> torch.Tensor:
        """L1 norm of the normalised interaction coefficients (sparse interactions)."""
        _, w = self.get_mobius_capacities()
        return w.abs().sum()

    def forward(self, x):
        """
        x shape: [N, G, width, K]
        """
        v_norm, W_pairs_norm = self.get_mobius_capacities()

        # --- 1. Linear Singleton Term: sum(v_i * x_i) ---
        # [N, G, width, K] * [G, K] -> [N, G, width]
        linear_term = torch.einsum('ngwk, gk -> ngw', x, v_norm.to(x.dtype))
        if self.additive:
            return linear_term

        # --- 2. Pairwise Interaction Term: sum(w_ij * min(x_i, x_j)) on unsorted inputs ---
        x_min = torch.minimum(x[..., self.i_idx], x[..., self.j_idx])  # [N, G, width, Num_Pairs]
        interaction_term = torch.einsum('ngwp, gp -> ngw', x_min, W_pairs_norm.to(x.dtype))

        return linear_term + interaction_term
