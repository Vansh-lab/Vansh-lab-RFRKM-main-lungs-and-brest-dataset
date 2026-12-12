"""Proof that quantum_fast.py equals Qiskit-Aer in distribution (needs: pip install qiskit qiskit-aer).
Writes results/breast2_fast_quantum_test.json and prints PASS/FAIL. Run:  python test_fast_quantum.py"""
import json, math, os, sys, numpy as np, torch
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quantum_fast import _sample_E, _FastQFn
import qiskit
from qiskit import transpile
from qiskit.circuit import Parameter
from qiskit_aer import Aer

backend = Aer.get_backend("aer_simulator"); th = Parameter("theta")
qc = qiskit.QuantumCircuit(1); qc.h(0); qc.barrier(); qc.ry(th, 0); qc.measure_all(); tqc = transpile(qc, backend)
thetas = [-3.0, -1.5, -0.4, 0.0, 0.7, 1.5707963, 2.5, 3.0]
R, SH = 3000, 100
out = dict(thetas=thetas, repeats=R, shots=SH, rows=[]); ok = True
torch.manual_seed(0)
for t in thetas:
    # Aer: R independent 100-shot experiments (ResQ: one run per call) -> count of '1'
    job = backend.run(tqc, shots=SH, parameter_binds=[{th: [t] * R}]); res = job.result()
    c1 = np.array([res.get_counts(i).get("1", 0) for i in range(R)])
    f = _sample_E(torch.full((R,), t), SH).numpy() * SH; f = np.rint(f).astype(int)
    p = (1 + math.sin(t)) / 2
    # (1) exact probability: Aer mean count vs analytic (z-test)
    z = (c1.mean() - SH * p) / math.sqrt(SH * p * (1 - p) / R + 1e-12) if 0 < p < 1 else 0.0
    # (2) distribution equality Aer vs fast: two-sample chi-square on pooled bins (bins with expected >=5)
    lo, hi = min(c1.min(), f.min()), max(c1.max(), f.max()); bins = np.arange(lo, hi + 2)
    a, _ = np.histogram(c1, bins); b, _ = np.histogram(f, bins)
    m = (a + b) >= 10
    chi = pval = float("nan")
    if m.sum() >= 2:
        tab = np.vstack([a[m], b[m]]); chi, pval, _, _ = stats.chi2_contingency(tab)
    # (3) both vs Binomial KS-like check with the analytic pmf
    ks_p = stats.chisquare(b[m], f_exp=(stats.binom.pmf(np.arange(lo, hi + 1), SH, p)[m] * R) * (b[m].sum() / (stats.binom.pmf(np.arange(lo, hi + 1), SH, p)[m] * R).sum()))[1] if m.sum() >= 3 else float("nan")
    row = dict(theta=t, p_analytic=p, aer_mean_count=float(c1.mean()), fast_mean_count=float(f.mean()), z_aer_vs_analytic=float(z), chi2_aer_vs_fast_p=float(pval), chi2_fast_vs_binom_p=float(ks_p))
    out["rows"].append(row); print(row)
    if abs(z) > 4 or (not math.isnan(pval) and pval < 1e-3): ok = False
# gradient: parameter shift mean = cos(theta)/2
gr = []
for t in thetas:
    x = torch.full((200000,), t, requires_grad=True); y = _FastQFn.apply(x, SH, math.pi / 2); y.sum().backward()
    g = x.grad.mean().item(); se = x.grad.std().item() / math.sqrt(len(x)); gr.append(dict(theta=t, grad_mean=g, expected=math.cos(t) / 2, z=(g - math.cos(t) / 2) / (se + 1e-12)))
    if abs(gr[-1]["z"]) > 4: ok = False
out["grad"] = gr; out["PASS"] = ok; print("grad:", gr)
os.makedirs("results", exist_ok=True); json.dump(out, open("results/breast2_fast_quantum_test.json", "w"), indent=1)
print("PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
