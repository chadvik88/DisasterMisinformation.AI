"""Score fusion that ignores modalities the caller did not provide."""


def label_confidence(score):
    if score >= 0.7:
        return "HIGH"
    if score >= 0.3:
        return "MODERATE"
    return "LOW"


def _real_mass(pred, conf):
    if pred is None:
        return None
    if conf is None:
        conf = 1.0
    conf = float(conf)
    return conf if pred == "real" else 1.0 - conf


def ensemble_with_gnn(
    text_pred,
    text_conf,
    clip_pred=None,
    clip_conf=None,
    gnn_pred=None,
    gnn_conf=None,
    alpha=0.4,
    beta=0.3,
    gamma=0.3,
):
    """Weighted vote over the modalities that were actually supplied.

    A missing image or graph is left out. It is not treated as a "real" vote.
    A confident "fake" pulls the score down. The returned score is the
    weighted share of evidence for "real", in [0, 1].
    """
    weighted = []
    if text_pred is not None:
        weighted.append((alpha, _real_mass(text_pred, text_conf)))
    if clip_pred is not None:
        weighted.append((beta, _real_mass(clip_pred, clip_conf)))
    if gnn_pred is not None:
        weighted.append((gamma, _real_mass(gnn_pred, 1.0 if gnn_conf is None else gnn_conf)))
    if not weighted:
        return "unknown", 0.0
    weight_sum = sum(weight for weight, _ in weighted)
    score = sum(weight * mass for weight, mass in weighted) / weight_sum
    label = "real" if score >= 0.5 else "fake"
    return label, round(score, 3)
