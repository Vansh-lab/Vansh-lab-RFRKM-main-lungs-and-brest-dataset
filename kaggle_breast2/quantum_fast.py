"""Fast exact-in-distribution simulator of the ResQ 1-qubit layer (H -> RY(theta) -> measure, 100 shots).

State after H then RY(theta) on |0>:  amplitude(|1>) = (sin(theta/2)+cos(theta/2))/sqrt2  ->  P(1) = (1+sin(theta))/2.
Qiskit-Aer with `shots` shots returns counts ~ Binomial(shots, P(1)); the layer output is count1/shots (= sum(state*prob) in ResQ_model.py).
Gradient = parameter shift 0.5*(E(theta+shift) - E(theta-shift)), each E sampled independently with `shots` shots (as in ResQ).
Not bit-identical to Aer (different RNG), equal in distribution. Verified by test_fast_quantum.py before use.
"""
import math, torch, torch.nn as nn


def _sample_E(theta, shots, gen=None):
    p = ((1.0 + torch.sin(theta.double())) / 2.0).clamp(0, 1)
    k = torch.binomial(torch.full_like(p, float(shots)), p, generator=gen) if gen is not None else torch.binomial(torch.full_like(p, float(shots)), p)
    return (k / shots).to(theta.dtype)


class _FastQFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, theta, shots, shift):
        ctx.save_for_backward(theta); ctx.shots, ctx.shift = shots, shift
        return _sample_E(theta, shots)

    @staticmethod
    def backward(ctx, grad_out):
        (theta,) = ctx.saved_tensors
        g = 0.5 * (_sample_E(theta + ctx.shift, ctx.shots) - _sample_E(theta - ctx.shift, ctx.shots))
        return g * grad_out, None, None


class FastQuantum(nn.Module):
    """Input (B,1) classical output -> (B,2) = [E, 1-E] like QuantumClassifier in ResQ_model.py."""
    def __init__(self, shots=100, shift=math.pi / 2):
        super().__init__(); self.shots, self.shift = shots, shift

    def forward(self, x):
        e = _FastQFn.apply(x.float(), self.shots, self.shift)
        return torch.cat([e, 1 - e], dim=-1)
