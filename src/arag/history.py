"""Парная оценка одинаковых систем при разных окнах истории."""

import csv
from itertools import combinations
from pathlib import Path
from statistics import mean

from .metrics import per_query, read_jsonl, records_to_run
from .stats import holm, paired_bootstrap, randomization_test

WINDOWS = ("0", "6", "all")


def history_config(cfg, window):
    return cfg | {
        "runs_dir": str(Path(cfg["runs_dir"]) / "history" / window),
        "search_history_window": None if window == "all" else int(window),
        "retrieval": cfg["retrieval"] | {"user_concat_max_turns": None},
        "llm": cfg["llm"] | {"max_history_turns": None},
    }


def _systems(root, dataset, ids):
    systems = {}
    for directory, prefix in ((dataset, ""), (f"{dataset}_routes", "route/")):
        for path in sorted((root / directory).glob("*.jsonl")):
            records = [r for r in read_jsonl(path) if r["task_id"] in ids]
            if len(records) != len({r["task_id"] for r in records}):
                raise ValueError(f"Повторяющиеся ID ходов в {path}")
            systems[prefix + path.stem.replace("__", ":")] = {r["task_id"]: r for r in records}
    return systems


def summarize_history(runs_dir, dataset, tasks, qrels, trials):
    root = Path(runs_dir) / "history"
    by = {t.task_id: t for t in tasks if t.user_turn > 1 and t.task_id in qrels}
    runs = {w: _systems(root / w, dataset, by) for w in WINDOWS}
    systems = runs["0"].keys()
    if not systems or any(runs[w].keys() != systems for w in WINDOWS):
        raise ValueError("Нужны одинаковые наборы систем в окнах 0, 6 и all")

    rows = []
    long = {i for i, t in by.items() if len(t.history) > 6}
    for name in systems:
        records = {w: runs[w][name] for w in WINDOWS}
        ids = records["0"].keys()
        if any(records[w].keys() != ids for w in WINDOWS):
            raise ValueError(f"Для {name} наборы ходов в трёх окнах различаются")
        scores = {w: per_query(qrels, records_to_run(list(records[w].values())), (5,)) for w in WINDOWS}
        for label, selected in (("later_turns", sorted(ids)), ("history_gt_6", sorted(ids & long))):
            if not selected:
                continue
            groups = [by[i].conversation_id for i in selected]
            summaries = {}
            for w in WINDOWS:
                search = [records[w][i] for i in selected]
                summaries[w] = {
                    "ndcg": [scores[w][i]["ndcg_cut_5"] for i in selected],
                    "recall": mean(scores[w][i]["recall_5"] for i in selected),
                    "llm_tokens": mean(r["prompt_tokens"] + r["completion_tokens"] for r in search),
                    "latency_ms": mean(r["latency_ms"]["total"] for r in search),
                }
            for a, b in combinations(WINDOWS, 2):
                src, dst = summaries[a], summaries[b]
                diff, lo, hi = paired_bootstrap(src["ndcg"], dst["ndcg"], trials, groups=groups)
                p = randomization_test(src["ndcg"], dst["ndcg"], trials, groups=groups)
                rows.append({"slice": label, "system": name, "n": len(selected), "from": a, "to": b,
                             "baseline_ndcg_5": mean(src["ndcg"]), "ndcg_5": mean(dst["ndcg"]),
                             "delta_ndcg_5": diff, "ci_low": lo, "ci_high": hi, "p": p, "p_holm": "",
                             "baseline_recall_5": src["recall"], "recall_5": dst["recall"],
                             **{f"baseline_{k}": src[k] for k in ("llm_tokens", "latency_ms")},
                             **{k: dst[k] for k in ("llm_tokens", "latency_ms")}})
    if not rows:
        raise ValueError("Нет общих последующих ходов с qrels")
    for label in ("later_turns", "history_gt_6"):
        family = [r for r in rows if r["slice"] == label and not r["system"].startswith(("last:", "gold_rewrite:"))]
        for row, adjusted in zip(family, holm([r["p"] for r in family])):
            row["p_holm"] = adjusted

    out = root / f"{dataset}_summary.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows, out
