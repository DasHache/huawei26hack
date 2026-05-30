import numpy as np


TAIL_SHORT = 64
TAIL_LONG = 256
TOPK = 16

INSTABILITY_THRESHOLD = 0.09
OVERLAP_THRESHOLD = 0.68
HEAD_GROWTH_THRESHOLD = 0.05

TREND_WEIGHT = 0.35
ACCEL_WEIGHT = 0.15
TOPK_BONUS = 0.05

MOVE_COST_WEIGHT = 0.16
MIN_PAR_GAIN = 0.002
LAYER_MOVE_PENALTY = 0.08

_STATE = {}


def _tail_mean(hotness, length):
    length = min(hotness.shape[0], length)
    return hotness[-length:].astype(np.float64).mean(axis=0)


def _layer_instability(hotness):
    recent = hotness[-min(hotness.shape[0], TAIL_SHORT):].astype(np.float64)
    if recent.shape[0] < 2:
        return np.ones(hotness.shape[1], dtype=np.float64)
    deltas = recent[1:] - recent[:-1]
    mean_abs_delta = np.mean(np.abs(deltas), axis=(0, 2))
    mean_load = np.maximum(np.mean(recent, axis=(0, 2)), 1.0)
    return mean_abs_delta / mean_load


def _topk_mask(weight, k):
    topk = min(k, weight.shape[1])
    idx = np.argpartition(weight, -topk, axis=1)[:, -topk:]
    mask = np.zeros_like(weight, dtype=bool)
    rows = np.arange(weight.shape[0])[:, None]
    mask[rows, idx] = True
    return mask


def _head_share(weight, mask):
    return (weight * mask).sum(axis=1) / np.maximum(weight.sum(axis=1), 1.0)


def _build_adjusted_weight(hotness):
    hotness_f = hotness.astype(np.float64)
    base_weight = hotness_f.sum(axis=0)
    window_mean = hotness_f.mean(axis=0)
    current = hotness_f[-1]
    short_mean = _tail_mean(hotness_f, TAIL_SHORT)
    long_mean = _tail_mean(hotness_f, TAIL_LONG)

    accel_tail = hotness_f[-min(hotness_f.shape[0], 8):]
    split = accel_tail.shape[0] // 2
    if split > 0:
        last_half = accel_tail[-split:].mean(axis=0)
        prev_half = accel_tail[:-split].mean(axis=0)
    else:
        last_half = short_mean
        prev_half = short_mean

    instabilities = _layer_instability(hotness_f)
    window_topk = _topk_mask(window_mean, TOPK)
    short_topk = _topk_mask(short_mean, TOPK)
    overlap = (window_topk & short_topk).sum(axis=1) / float(min(TOPK, window_mean.shape[1]))
    head_growth = _head_share(short_mean, short_topk) - _head_share(window_mean, window_topk)

    trend_ratio = np.maximum(short_mean - long_mean, 0.0) / np.maximum(long_mean, 1.0)
    accel_ratio = np.maximum(last_half - prev_half, 0.0) / np.maximum(short_mean, 1.0)
    persistent = short_mean > long_mean * 1.03

    layer_gate = (
        (instabilities >= INSTABILITY_THRESHOLD)
        & ((overlap <= OVERLAP_THRESHOLD) | (head_growth >= HEAD_GROWTH_THRESHOLD))
    )
    layer_gate_2d = layer_gate[:, None]

    adjusted = base_weight.copy()
    adjusted *= 1.0 + layer_gate_2d * short_topk * persistent * (
        TREND_WEIGHT * trend_ratio + ACCEL_WEIGHT * accel_ratio
    )
    adjusted *= 1.0 + layer_gate_2d * short_topk * TOPK_BONUS
    return adjusted, current, short_mean, window_mean, instabilities


def _balanced_packing(weight, num_packs):
    num_layers, num_groups = weight.shape
    groups_per_pack = num_groups // num_packs
    pack_index = np.full((num_layers, num_groups), -1, dtype=np.int64)
    rank_in_pack = np.full((num_layers, num_groups), -1, dtype=np.int64)
    for layer in range(num_layers):
        order = np.argsort(weight[layer])[::-1]
        pack_weights = [0.0] * num_packs
        pack_items = [0] * num_packs
        for group in order:
            best_pack = min(
                (pack for pack in range(num_packs) if pack_items[pack] < groups_per_pack),
                key=lambda pack: pack_weights[pack],
            )
            pack_index[layer, group] = best_pack
            rank_in_pack[layer, group] = pack_items[best_pack]
            pack_weights[best_pack] += float(weight[layer, group])
            pack_items[best_pack] += 1
    return pack_index, rank_in_pack


def _replicate_experts(weight, num_phy):
    num_layers, num_log = weight.shape
    phy2log = np.tile(np.arange(num_phy, dtype=np.int64), (num_layers, 1))
    logcnt = np.ones((num_layers, num_log), dtype=np.int64)
    for phy in range(num_log, num_phy):
        score = weight / logcnt
        redundant_indices = np.argmax(score, axis=1)
        phy2log[:, phy] = redundant_indices
        logcnt[np.arange(num_layers), redundant_indices] += 1
    return phy2log, logcnt


def _inverse_perm(perm):
    inv = np.empty_like(perm)
    rows = np.arange(perm.shape[0])[:, None]
    inv[rows, perm] = np.arange(perm.shape[1], dtype=np.int64)
    return inv


def _deployment_from_weight(weight, n_device, n_red_expert):
    num_layers, num_logical_experts = weight.shape
    num_replicas = num_logical_experts + n_red_expert
    slots = num_replicas // n_device
    phy2log, logcnt = _replicate_experts(weight, num_replicas)
    tokens_per_phy = (weight / logcnt)[np.arange(num_layers)[:, None], phy2log]
    pack_index, rank_in_pack = _balanced_packing(tokens_per_phy, n_device)
    phy2pphy = pack_index * slots + rank_in_pack
    pphy2phy = _inverse_perm(phy2pphy)
    return phy2log[np.arange(num_layers)[:, None], pphy2phy].reshape(
        num_layers, n_device, slots
    )


def _init_nondefault_deploy_table(n_device, n_expert, n_red_expert):
    n_exp_per_dev = (n_expert + n_red_expert) // n_device
    deploy = np.zeros((n_device, n_exp_per_dev), dtype=np.int64)
    for device in range(n_device):
        for slot in range(n_exp_per_dev - 1):
            deploy[device, slot] = (device * (n_exp_per_dev - 1) + slot) % n_expert
        deploy[device, -1] = deploy[device, -2]
    return deploy


def _layer_par(hotness, deployment):
    cut = np.bincount(deployment.reshape(-1), minlength=hotness.shape[0])
    weights = hotness / np.clip(cut, 1, None)
    loads = weights[deployment.reshape(-1)].reshape(deployment.shape).sum(-1)
    return float(loads.max() / loads.mean())


def _mean_par(hotness, deployment):
    pars = []
    for layer_idx in range(hotness.shape[0]):
        pars.append(_layer_par(hotness[layer_idx], deployment[layer_idx]))
    return float(np.mean(pars))


def rebalance(hotness, n_device, n_red_expert):
    hotness = np.asarray(hotness)
    n_layers = hotness.shape[1]
    n_experts = hotness.shape[2]
    state_key = (n_layers, n_experts, n_device, n_red_expert)

    state = _STATE.get(state_key)
    if state is None:
        current_deployment = np.array(
            [_init_nondefault_deploy_table(n_device, n_experts, n_red_expert) for _ in range(n_layers)]
        )
        state = {"deployment": current_deployment}
        _STATE[state_key] = state

    current_deployment = state["deployment"]
    adjusted_weight, current, short_mean, window_mean, instabilities = _build_adjusted_weight(hotness)
    candidate_deployment = _deployment_from_weight(adjusted_weight, n_device, n_red_expert)

    eval_hotness = 0.55 * window_mean + 0.30 * short_mean + 0.15 * current
    current_par = _mean_par(eval_hotness, current_deployment)
    candidate_par = _mean_par(eval_hotness, candidate_deployment)
    par_gain = current_par - candidate_par
    move_fraction = float(np.mean(current_deployment != candidate_deployment))
    utility = par_gain - MOVE_COST_WEIGHT * move_fraction

    if par_gain < MIN_PAR_GAIN or utility <= 0.0:
        return False, np.array([], dtype=np.int64), candidate_deployment, None

    layer_scores = np.zeros(n_layers, dtype=np.float64)
    current_layer_pars = np.zeros(n_layers, dtype=np.float64)
    for layer_idx in range(n_layers):
        current_layer_par = _layer_par(eval_hotness[layer_idx], current_deployment[layer_idx])
        candidate_layer_par = _layer_par(eval_hotness[layer_idx], candidate_deployment[layer_idx])
        move_cost = float(np.mean(current_deployment[layer_idx] != candidate_deployment[layer_idx]))
        current_layer_pars[layer_idx] = current_layer_par
        layer_scores[layer_idx] = (
            (current_layer_par - candidate_layer_par)
            - LAYER_MOVE_PENALTY * move_cost
            + 0.02 * current_layer_par
        )

    state["deployment"] = candidate_deployment.copy()
    layers_priority = np.argsort(layer_scores)[::-1].astype(np.int64)
    return True, layers_priority, candidate_deployment, {
        "layer_scores": layer_scores,
        "current_layer_pars": current_layer_pars,
        "instabilities": instabilities,
    }
