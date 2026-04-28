from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, jaccard_score
import numpy as np

def ARI_score(nodes, train_com, pred_com):
    train_set = set(train_com)
    pred_set = set(pred_com)
    node_set = set(nodes)

    both_positive = len(train_set & pred_set)
    train_only = len(train_set - pred_set)
    pred_only = len(pred_set - train_set)
    both_negative = len(node_set - train_set - pred_set)

    def comb2(value):
        return value * (value - 1) / 2

    index = (
        comb2(both_positive)
        + comb2(train_only)
        + comb2(pred_only)
        + comb2(both_negative)
    )
    true_pairs = comb2(both_positive + train_only) + comb2(pred_only + both_negative)
    pred_pairs = comb2(both_positive + pred_only) + comb2(train_only + both_negative)
    total_pairs = comb2(len(node_set))

    if total_pairs == 0:
        return 1.0

    expected_index = true_pairs * pred_pairs / total_pairs
    max_index = 0.5 * (true_pairs + pred_pairs)
    denominator = max_index - expected_index

    if denominator == 0:
        return 1.0

    return (index - expected_index) / denominator

def f1_score(pre_com, true_com):

    set_a = set(pre_com)
    set_b = set(true_com)

    intersection = set_a.intersection(set_b)
    precision = len(intersection) / len(set_b) if len(set_b) > 0 else 0
    recall = len(intersection) / len(set_a) if len(set_a) > 0 else 0

    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    return f1

def nmi_score(pre_com, true_com, num_node):
    total_nodes = np.arange(num_node)
    pre = np.array([1 if node in pre_com else 0 for node in total_nodes])
    true = np.array([1 if node in true_com else 0 for node in total_nodes])

    nmi = normalized_mutual_info_score(pre, true)

    return nmi

def jac_score(pre_com, true_com):
    set1 = set(pre_com)
    set2 = set(true_com)

    jac = len(set1.intersection(set2)) / len(set1.union(set2))

    return jac

def matrics(pre_coms, true_coms, num_node):
    f1_sum, nmi_sum, jac_sum = 0, 0, 0

    for i in range(len(true_coms)):
        f1_sum += f1_score(pre_coms[i], true_coms[i])
        nmi_sum += nmi_score(pre_coms[i],  true_coms[i], num_node)
        jac_sum += jac_score(pre_coms[i],  true_coms[i])

    return f1_sum / len(true_coms), nmi_sum / len(true_coms), jac_sum / len(true_coms)

def boxline(pre_coms, true_coms, num_node):
    f1, nmi, jac = [], [], []

    for i in range(len(true_coms)):
        f1.append(f1_score(pre_coms[i], true_coms[i]))
        nmi.append(nmi_score(pre_coms[i],  true_coms[i], num_node))
        jac.append(jac_score(pre_coms[i],  true_coms[i]))

    return f1, nmi, jac
