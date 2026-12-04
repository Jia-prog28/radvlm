import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from radvlm.eval.metrics import macro, per_class_auroc, pos_weights

def test_auroc_and_nan():
    y = np.array([[0, 1], [1, 1], [0, 1], [1, 1]]); p = np.array([[.1, .5], [.9, .5], [.2, .5], [.8, .5]])
    s = per_class_auroc(y, p, ["a", "b"])
    assert s["a"] == 1.0 and s["b"] != s["b"] and macro(s) == 1.0

def test_pos_weights_clipped():
    y = np.zeros((1000, 2)); y[:2, 0] = 1; y[:500, 1] = 1
    w = pos_weights(y, 50.0)
    assert w[0] == 50.0 and w[1] == 1.0
