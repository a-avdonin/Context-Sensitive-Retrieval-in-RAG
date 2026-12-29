# Воспроизведение эксперимента

Запустите из корня проекта после [подготовки окружения](../README.md#запуск). Для пересчёта с текущим `config.yaml` используйте копию проекта с пустым каталогом `runs/`.

В таблице 7 у Ridge и Random одинаковое число вызовов CHIQ на последующих ходах с qrels. Для Ridge значение `--chiq-rate 0.5` задаёт порог по медиане прогнозов на обучающей части каждого разбиения. На отложенных диалогах фактическая доля может отличаться от половины. Random выбирает ровно `round(rate * N)` ходов из `N` без возвращения (сортировка по `task_id`, seed 0). Поэтому скрипт передаёт Random фактическую долю Ridge отдельно для каждого набора.

| Набор | Вызовы Ridge и Random в таблице 7 | `--chiq-rate` для Random | Вызовы Random при 0.5 |
|---|---:|---:|---:|
| MTRAG | 349 из 675 | 0.5170370370370371 | 338 |
| MTRAG-UN | 151 из 309 | 0.4886731391585761 | 154 |

При пересчёте выдач решения Ridge могут измениться. Чтобы повторить именно выборку Random из таблицы 7 на тех же ходах, используйте значения из столбца `--chiq-rate` вместо вычисленной доли.

```bash
(
  set -e

  arag run --dataset mtrag --strategies all
  arag run --dataset mtragun --strategies {last,user_concat,llm_rewrite,chiq}:{bm25,dense,hybrid}{,+rerank}

  arag route --dataset mtrag --router adaptive_rag --train-dataset mtragun
  arag route --dataset mtragun --router adaptive_rag --train-dataset mtrag

  for ds in mtrag mtragun; do
    arag oracle --dataset "$ds" --strategies {last,llm_rewrite}:{bm25,dense,hybrid}{,+rerank}
    for router in oracle rule rule_bm25_dense llm_nohist llm_nohist_rewrite llm_hist \
                  adaptive_rag llm_chiq chiq_always; do
      arag route --dataset "$ds" --router "$router"
    done
    arag route --dataset "$ds" --router chiq_ridge --chiq-rate 0.5
    ridge_rate=$(python - "runs/${ds}_routes/chiq_ridge.jsonl" <<'PY'
import sys
from arag.metrics import read_jsonl

later = [r for r in read_jsonl(sys.argv[1]) if r["rationale"] != "first_turn"]
print(sum(r["chiq_applied"] for r in later) / len(later))
PY
    )
    arag route --dataset "$ds" --router chiq_random --chiq-rate "$ridge_rate"
    arag answer --dataset "$ds" --run "runs/$ds/"*.jsonl "runs/${ds}_routes/"*.jsonl
  done
)
```
