"""Diagnostic: how much headroom is there over a literature-prior linear twin?"""
import numpy as np
from run_rsi import build_features, twin_spec, CHANNELS
from core.twin import StructuredTwin
from core.metrics import auroc, r2_score
from scipy.optimize import minimize

blob = np.load('data/mutation_library.npy', allow_pickle=True).item()
tasks, results = blob['tasks'], blob['results']
X, y_cls, y_reg = build_features(tasks, results)
rng = np.random.default_rng(7)
perm = rng.permutation(len(X))
n_tr, n_dev = int(0.55 * len(X)), int(0.15 * len(X))
idx_tr, idx_dev, idx_te = perm[:n_tr], perm[n_tr:n_tr + n_dev], perm[n_tr + n_dev:]
spec = twin_spec()
twin = StructuredTwin(spec, X[idx_tr])

th0, g0 = twin.init_genome()
p0 = twin.predict(th0, g0, X[idx_te])
print('prior (unfitted) test AUROC:', round(auroc(y_cls[idx_te], p0), 4))

# fitted linear (all prior signs kept, magnitudes free)
th_lin = twin.fit_closed_form(np.zeros(twin.q), X[idx_tr], y_cls[idx_tr], ridge=1e-2)
print('fitted linear test AUROC:', round(auroc(y_cls[idx_te], twin.predict(th_lin, np.zeros(twin.q), X[idx_te])), 4))
print('linear main weights:', dict(zip(spec.base_names, np.round(th_lin[1:1 + twin.p], 2))))

# regression on continuous hazard
print('prior hazard R²:', round(r2_score(y_reg[idx_te], twin.predict(th0, g0, X[idx_te])), 3))
print('fitted linear hazard R²:', round(r2_score(y_reg[idx_te], twin.predict(th_lin, np.zeros(twin.q), X[idx_te])), 3))
print('label frac', y_cls.mean(), '| hazard mean/std', y_reg.mean().round(2), y_reg.std().round(2))
print('EAD frac', np.mean([r['n_ead'] > 0 for r in results]))
