# Воспроизведение экспериментов

Опубликованный эксперимент использует полную историю и разные параметры chat-вызовов для поиска и оценки ответов. [Настройки по этапам](methodology.md#настройки-прогона) · [Полный повторный прогон](#повторный-прогон-с-полной-историей)

## Подготовка окружения

Запускайте команды из корня репозитория с Python 3.10 или новее. Для прогона BM25 без лабораторного API достаточно зависимостей `.[dev]`. Полное сравнение использует `.[neural,dev]` для локального реранкера.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -e ".[neural,dev]"
./scripts/download_data.sh
git -C data/mt-rag-benchmark rev-parse HEAD
python -m pytest -q
```

Скрипт загружает или обновляет копию IBM `mt-rag-benchmark` в `data/mt-rag-benchmark`. Для опубликованных здесь результатов использована ревизия `e0970de1b1207c2a9506adf238e6e1a22037e38a`. Если новая копия указывает на другую ревизию, перед индексацией загрузите и выберите использованный коммит:

```bash
git -C data/mt-rag-benchmark fetch --depth 1 origin e0970de1b1207c2a9506adf238e6e1a22037e38a
git -C data/mt-rag-benchmark switch --detach e0970de1b1207c2a9506adf238e6e1a22037e38a
```

Создайте `.env` из [шаблона](../.env.example), если файла ещё нет. Укажите полученные в лаборатории `LLM_BASE_URL` и `LLM_API_KEY`. В [config.yaml](../config.yaml) заданы имена моделей, параметры ретриверов и каталоги данных, индексов и прогонов. `arag index` строит dense-индексы по четырём общим корпусам. Они используются на обоих датасетах.

```bash
source .env
arag llm-check
arag rerank-check
```

## Сводки и парные тесты

Команды читают сохранённые прогоны. Для сравнения по Correctness применяется `answers-summary`, для nDCG@5 — `significance`.

```bash
for ds in mtrag mtragun; do
  arag eval --dataset "$ds" --slice later_turns
  for slice in all later_turns; do
    arag routes-summary --dataset "$ds" --slice "$slice"
    arag answers-summary --dataset "$ds" --slice "$slice" --baseline llm_rewrite:dense+rerank
  done
  arag significance --dataset "$ds" --slice later_turns --baseline llm_rewrite:dense+rerank
done
```

Для контроля истории на каждом датасете замените базу на `route/llm_nohist_rewrite` и прочитайте строку `route/llm_hist`. Для переноса используйте базу `route/adaptive_rag` и строку `route/adaptive_rag_from_mtragun` на MTRAG или `route/adaptive_rag_from_mtrag` на MTRAG-UN. Для этих пар смотрите столбец `p`. Для Completeness добавьте к `answers-summary` аргумент `--metric completeness`. [Интерпретация парных тестов](methodology.md#значимость)

## Файлы прогонов и повторный запуск

Поиск сохраняется в `runs/<dataset>/`, выбор роутера — в `runs/<dataset>_routes/`, ответы и оценки судьи — в `runs/<dataset>_answers/`. В имени файла стратегии двоеточие заменяется на `__`. CSV-сводки находятся непосредственно в `runs/`. Поля `n` и `judged` показывают число ответов и число валидных оценок. В Git хранятся отчёты, а данные, индексы, кэш и JSONL-прогоны остаются локально.

Для обновления таблиц по готовым JSONL достаточно блока со сводками. Если имеются только поисковые прогоны, начните с `arag answer`. Оракул по 12 конфигурациям сохранён в `mtrag_routes/oracle_12.jsonl` и `mtragun_routes/oracle_12.jsonl`. При вызове `arag oracle` без `--strategies` учитываются все фиксированные прогоны, доступные на момент запуска.

Для пилота с отдельными результатами задайте `runs_dir` в копии конфигурации и используйте `arag --config <файл> <команда>`. Без флага `--overwrite` команда `run` пропускает существующие JSONL. Имена моделей в конфигурации — идентификаторы лабораторного API. Серверную версию модели и окружение имеет смысл фиксировать отдельно при повторении.

Для сопоставления задержек зафиксируйте одинаковые оборудование, сервер и параллелизм. `--workers 1` устанавливает последовательные вызовы на поддерживающих его этапах. Для эмбеддингов Adaptive-RAG задайте `llm.workers: 1` в конфигурации. Отдельный `cache_dir` исключает повторное использование старых времён. При смене корпуса или параметров индексации перестройте индексы. Для прямой оценки времени ответа измеряйте полный запрос от выбора стратегии до получения ответа. Показатели README рассчитаны по сохранённым длительностям этапов поиска.

## Повторный прогон с полной историей

Команды рассчитаны на Bash или Zsh. Снимок `281ccd0` задаёт thinking, температуру 0.0 и лимит 10 000 токенов генерации для переписывания и роутинга. Снимок `cd5c74f` задаёт температуру 0.3, выключенный thinking и лимит 15 000 токенов для генерации и оценки ответов. Оба снимка используют полную историю и один каталог `runs/`. Текущий `config.yaml` соответствует снимку ответа. Команды ниже перезаписывают одноимённые файлы. [Методика](methodology.md#настройки-прогона)

```bash
(
  set -e
  source venv/bin/activate
  source .env

  search_cfg=$(mktemp)
  answer_cfg=$(mktemp)
  trap 'rm -f -- "$search_cfg" "$answer_cfg"' EXIT
  git show 281ccd0:config.yaml > "$search_cfg"
  git show cd5c74f:config.yaml > "$answer_cfg"

  search() { arag --config "$search_cfg" "$@"; }
  answer() { arag --config "$answer_cfg" "$@"; }

  search llm-check
  search index
  search run --dataset mtrag --strategies all --overwrite
  search run --dataset mtragun --strategies {last,user_concat,llm_rewrite,chiq}:{bm25,dense,hybrid}{,+rerank} --overwrite

  for ds in mtrag mtragun; do
    search oracle --dataset "$ds" --strategies {last,llm_rewrite}:{bm25,dense,hybrid}{,+rerank}
    search route --dataset "$ds" --router oracle
    mv "runs/${ds}_routes/oracle.jsonl" "runs/${ds}_routes/oracle_12.jsonl"

    search oracle --dataset "$ds"
    for router in oracle oracle_cheap rule llm_nohist llm_nohist_rewrite llm_hist adaptive_rag; do
      search route --dataset "$ds" --router "$router"
    done
    search route --dataset "$ds" --router fixed --fixed llm_rewrite:dense+rerank
  done
  for strategy in last:bm25 last:dense last:hybrid+rerank; do
    search route --dataset mtrag --router fixed --fixed "$strategy"
  done

  search route --dataset mtrag --router adaptive_rag --train-dataset mtragun
  search route --dataset mtragun --router adaptive_rag --train-dataset mtrag

  answer llm-check
  for ds in mtrag mtragun; do
    answer answer --dataset "$ds" --k 5 --run "runs/$ds/"*.jsonl "runs/${ds}_routes/"*.jsonl
    arag eval --dataset "$ds" --slice later_turns
    arag analyze --dataset "$ds"
    for slice in all later_turns; do
      arag routes-summary --dataset "$ds" --slice "$slice"
      arag answers-summary --dataset "$ds" --slice "$slice" --baseline llm_rewrite:dense+rerank
    done
    arag significance --dataset "$ds" --slice later_turns --baseline llm_rewrite:dense+rerank
  done
)
```

На MTRAG ожидаются 30 фиксированных стратегий и 13 route-файлов, на MTRAG-UN — 24 и 10 соответственно. Шесть вариантов `gold_rewrite` применяются на MTRAG, где есть человеческие переформулировки. `oracle_12` выбирает из одинаковых 12 конфигураций, а `oracle` и `oracle_cheap` учитывают расширенный набор.

Ключ кэша chat-вызовов включает промпт, температуру, лимит генерации и параметры thinking. Совпадающие эмбеддинги и оценки реранкера могут повторно использоваться из кэша. Совпадающие вызовы генерации и судьи повторно используются внутри этапа оценки.

## Калибровка судьи

Исторические калибровки находятся в [v1](results/judge_calibration_qwen.md) и [v2](results/judge_calibration_qwen_v2.md). Для новой калибровки в условиях опубликованной оценки ответов используйте обычный `config.yaml` из `cd5c74f` и отдельный файл результата:

```bash
source .env
arag judge-calibrate --out runs/judge_calibration_full_history.md
```
