"""Решение о втором поиске по результатам первой выдачи."""

import random
import time
from statistics import mean, pstdev

import numpy as np

from .data import DOMAINS
from .llm import format_history, history_tail, parallel_map, parse_json
from .metrics import per_query, records_to_run
from .retrievers import rrf
from .routers import RuleRouter

BASE = "llm_rewrite:hybrid+rerank"
EXTRA = "chiq:hybrid"
POLICIES = ("chiq_ridge", "llm_chiq", "chiq_random", "chiq_always")


def _features(task, record, rule, history_window):
    scores = [s for _, s in record["hits"]] or [0.0]
    first = scores[0]
    flags = rule.features(task)
    return [first, first - scores[min(1, len(scores) - 1)], first - scores[min(4, len(scores) - 1)],
            first - scores[-1], mean(scores), pstdev(scores), len(history_tail(task.history, history_window)),
            len(task.query.split()),
            flags["anaphora"], flags["short"], flags["no_question"], *(task.domain == d for d in DOMAINS)]


def _ridge_decisions(tasks, base, fused, qrels, rate, history_window):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    before, after = (per_query(qrels, records_to_run(records), (5,))
                     for records in ([base[t.task_id] for t in tasks], [fused[t.task_id] for t in tasks]))
    ids = [t.task_id for t in tasks]
    y = np.array([after[i]["ndcg_cut_5"] - before[i]["ndcg_cut_5"] for i in ids])
    groups = [t.conversation_id for t in tasks]
    folds = min(5, len(set(groups)))
    if folds < 2:
        raise ValueError("chiq_ridge требует хотя бы два диалога с последующими ходами")

    rule = RuleRouter()
    features, feature_ms = [], []
    for t in tasks:
        start = time.perf_counter()
        features.append(_features(t, base[t.task_id], rule, history_window))
        feature_ms.append((time.perf_counter() - start) * 1000)
    x = np.asarray(features, dtype=float)
    decisions = {}
    for train, test in GroupKFold(n_splits=folds).split(x, groups=groups):
        model = make_pipeline(StandardScaler(), Ridge(alpha=30)).fit(x[train], y[train])
        threshold = float(np.quantile(model.predict(x[train]), 1 - rate))
        for i in test:
            start = time.perf_counter()
            gain = float(model.predict(x[i:i + 1])[0])
            use_chiq = rate == 1 or (rate > 0 and gain >= threshold)
            ms = feature_ms[i] + (time.perf_counter() - start) * 1000
            decisions[ids[i]] = (use_chiq, 0, 0, ms, f"predicted_gain={gain:+.4f}")
    return decisions


def _llm_decision(task, record, llm, model, history_turns, history_window):
    scores = ", ".join(f"{score:.4f}" for _, score in record["hits"])
    history = format_history(history_tail(task.history, history_window), history_turns)
    prompt = (
        "Decide whether to run a second retrieval pass using CHIQ, a context-enhanced query, "
        "and fuse it with the current result. Use it only if the rewritten query appears to miss "
        "important context or the reranker scores suggest the first pass has weak evidence. "
        'Return JSON only: {"use_chiq": true} or {"use_chiq": false}.\n\n'
        f"Conversation history:\n{history}\n\nUser question: {task.query}\nRewritten query: {record['query']}\n"
        f"Cross-encoder scores in rank order: [{scores}]"
    )
    result = llm.chat(model, [{"role": "user", "content": prompt}], max_tokens=64)
    selected = parse_json(result.text).get("use_chiq")
    rationale = "llm" if isinstance(selected, bool) else "parse_error"
    return selected is True, result.prompt_tokens, result.completion_tokens, result.latency_ms, rationale


def cascade_run(tasks, qrels, base, extra, policy, *, rate=0.5, llm=None, model=None, history_turns=None,
                history_window=None, workers=1, k=10, rrf_k=60):
    """Воспроизвести обе ветви по сохранённым выдачам, включая стоимость выбранных действий."""
    later = sorted((t for t in tasks if t.user_turn > 1), key=lambda t: t.task_id)
    fused, fusion_ms = {}, {}
    for t in later:
        i = t.task_id
        start = time.perf_counter()
        hits = rrf([base[i]["hits"], extra[i]["hits"]], k, rrf_k)
        fusion_ms[i] = (time.perf_counter() - start) * 1000
        fused[i] = {"task_id": i, "hits": hits}

    if policy == "chiq_ridge":
        decisions = _ridge_decisions(later, base, fused, qrels, rate, history_window)
    elif policy == "llm_chiq":
        chosen = parallel_map(lambda t: _llm_decision(t, base[t.task_id], llm, model, history_turns, history_window),
                              later, workers, "llm_chiq")
        decisions = {t.task_id: d for t, d in zip(later, chosen)}
    else:
        selected = {t.task_id for t in later} if policy == "chiq_always" else set(
            random.Random(0).sample([t.task_id for t in later], round(rate * len(later))))
        decisions = {t.task_id: (t.task_id in selected, 0, 0, 0.0, policy) for t in later}

    out = []
    for t in tasks:
        i = t.task_id
        use_chiq, prompt, completion, ms, rationale = decisions.get(i, (False, 0, 0, 0.0, "first_turn"))
        rec = dict(base[i])
        latency = dict(rec["latency_ms"], router=ms)
        latency["total"] += ms
        if use_chiq:
            rec["hits"] = fused[i]["hits"]
            latency["chiq"] = extra[i]["latency_ms"]["total"]
            latency["fusion"] = fusion_ms[i]
            latency["total"] += latency["chiq"] + latency["fusion"]
            prompt += extra[i]["prompt_tokens"]
            completion += extra[i]["completion_tokens"]
        rec["prompt_tokens"] += prompt
        rec["completion_tokens"] += completion
        out.append(rec | {"latency_ms": latency, "route": BASE, "rationale": rationale, "chiq_applied": use_chiq})
    return out
