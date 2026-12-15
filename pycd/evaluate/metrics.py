# PYCD/pycd/evaluate/metrics.py
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score, mean_squared_error


def accuracy(trues, preds, threshold=0.5):
    """
    Classification accuracy.

    Args:
        trues: list or array of true labels (0 or 1)
        preds: list or array of predicted probabilities
        threshold: probability threshold for binary decision

    Returns:
        float: accuracy score
    """
    preds_bin = [p >= threshold for p in preds]
    return accuracy_score(trues, preds_bin)


def auc(trues, preds):
    """
    Area Under the Receiver Operating Characteristic Curve (AUC).

    Args:
        trues: list or array of true labels (0 or 1)
        preds: list or array of predicted probabilities

    Returns:
        float: AUC score
    """
    return roc_auc_score(trues, preds)


def rmse(trues, preds):
    """
    Root Mean Squared Error.

    Args:
        trues: list or array of true values
        preds: list or array of predicted values

    Returns:
        float: RMSE
    """
    return mean_squared_error(trues, preds, squared=False)


def doa(proficiencies, q_matrix, logs):
    """
    Degree of Agreement (DOA) for cognitive diagnosis interpretability.

    Args:
        proficiencies (np.ndarray): shape (n_students, n_concepts), student's proficiency vectors
        q_matrix (np.ndarray): shape (n_exercises, n_concepts), binary relevance matrix
        logs (list of tuples): each tuple is (student_id, exercise_id, correctness)

    Returns:
        float: average DOA across concepts
    """
    n_students, n_concepts = proficiencies.shape
    n_exercises = q_matrix.shape[0]

    # Build response matrix, initialize with nan for missing
    responses = np.full((n_students, n_exercises), np.nan)
    for s_id, e_id, r in logs:
        responses[s_id, e_id] = r

    doa_scores = []
    # Iterate each concept
    for k in range(n_concepts):
        prof_k = proficiencies[:, k]
        # All ordered student pairs where prof[a] > prof[b]
        a_idx, b_idx = np.where(prof_k[:, None] > prof_k[None, :])
        Z = len(a_idx)
        if Z == 0:
            continue
        # Exercises involving concept k
        ex_idxs = np.where(q_matrix[:, k] == 1)[0]
        if len(ex_idxs) == 0:
            continue
        sum_ratio = 0.0
        for a, b in zip(a_idx, b_idx):
            ra = responses[a, ex_idxs]
            rb = responses[b, ex_idxs]
            # Only consider exercises both attempted
            mask = ~np.isnan(ra) & ~np.isnan(rb)
            cnt = mask.sum()
            if cnt > 0:
                sum_ratio += np.sum(ra[mask] > rb[mask]) / cnt
        doa_k = sum_ratio / Z
        doa_scores.append(doa_k)

    return float(np.mean(doa_scores)) if doa_scores else float('nan')
