# Воспроизведение эксперимента

Запустите из корня проекта после [подготовки окружения](../README.md#запуск). Для пересчёта с текущим `config.yaml` используйте копию проекта с пустым каталогом `runs/`.

```bash
(
  set -e

  arag run --dataset mtrag --strategies all
  arag run --dataset mtragun --strategies {last,user_concat,llm_rewrite,chiq}:{bm25,dense,hybrid}{,+rerank}

  arag route --dataset mtrag --router chiq_random --chiq-rate 0.517037037
  arag route --dataset mtragun --router chiq_random --chiq-rate 0.488673139
  arag route --dataset mtrag --router adaptive_rag --train-dataset mtragun
  arag route --dataset mtragun --router adaptive_rag --train-dataset mtrag

  for ds in mtrag mtragun; do
    arag oracle --dataset "$ds" --strategies {last,llm_rewrite}:{bm25,dense,hybrid}{,+rerank}
    for router in oracle rule rule_bm25_dense llm_nohist llm_nohist_rewrite llm_hist \
                  adaptive_rag llm_chiq chiq_ridge chiq_always; do
      arag route --dataset "$ds" --router "$router"
    done
    arag answer --dataset "$ds" --run "runs/$ds/"*.jsonl "runs/${ds}_routes/"*.jsonl
  done
)
```
