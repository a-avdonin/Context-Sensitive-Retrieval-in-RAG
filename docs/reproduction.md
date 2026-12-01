# Воспроизведение экспериментов

Для обычного запуска `arag` действует конфигурация с полной историей и thinking. [Команды для перезаписи прогонов](#повторный-прогон-с-полной-историей) приведены в конце. Блоки MTRAG и MTRAG-UN описывают порядок получения опубликованных таблиц на прежних настройках из ревизии `eb73649`.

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
arag index
```

## MTRAG

Команды рассчитаны на Bash или Zsh и пустой каталог `runs/` при воспроизведении с нуля. Сначала сохраните оракул по 12 стратегиям для README. Затем добавьте `user_concat` для оракула по 18 стратегиям из подробного отчёта и расширьте поиск до 30 стратегий.

```bash
arag run --dataset mtrag --strategies {last,llm_rewrite}:{bm25,dense,hybrid}{,+rerank}
arag oracle --dataset mtrag
arag route --dataset mtrag --router oracle
mv runs/mtrag_routes/oracle.jsonl runs/mtrag_routes/oracle_12.jsonl

arag run --dataset mtrag --strategies user_concat:{bm25,dense,hybrid}{,+rerank}
arag oracle --dataset mtrag
for router in oracle oracle_cheap; do
  arag route --dataset mtrag --router "$router"
done

arag run --dataset mtrag --strategies all
arag analyze --dataset mtrag
for strategy in last:bm25 last:dense last:hybrid+rerank llm_rewrite:dense+rerank; do
  arag route --dataset mtrag --router fixed --fixed "$strategy"
done
for router in rule llm_nohist llm_nohist_rewrite llm_hist adaptive_rag; do
  arag route --dataset mtrag --router "$router"
done

arag answer --dataset mtrag --k 5 --run \
  runs/mtrag/{last__bm25,last__dense,last__dense+rerank,last__hybrid+rerank}.jsonl \
  runs/mtrag/{llm_rewrite__dense+rerank,llm_rewrite__hybrid+rerank,chiq__dense+rerank,gold_rewrite__dense+rerank}.jsonl \
  runs/mtrag_routes/{rule,llm_nohist,llm_nohist_rewrite,llm_hist,adaptive_rag,oracle,oracle_12}.jsonl
```

Ожидаются ответы 15 конфигураций по 777 задачам с qrels, включая 675 последующих ходов. Отдельная команда `arag judge-calibrate --out runs/judge_calibration_qwen_v2.md` проверяет судью на ответах с человеческими оценками. [Калибровка v2](results/judge_calibration_qwen_v2.md)

## MTRAG-UN

Сохраните решения оракула по тем же 12 конфигурациям перед запуском `user_concat` и CHIQ. Всего получается 24 общие фиксированные стратегии.

```bash
arag run --dataset mtragun --strategies {last,llm_rewrite}:{bm25,dense,hybrid}{,+rerank}
arag oracle --dataset mtragun
arag route --dataset mtragun --router oracle
arag run --dataset mtragun --strategies {user_concat,chiq}:{bm25,dense,hybrid}{,+rerank}

arag route --dataset mtragun --router fixed --fixed llm_rewrite:dense+rerank
for router in rule llm_nohist llm_hist llm_nohist_rewrite adaptive_rag; do
  arag route --dataset mtragun --router "$router"
done
arag answer --dataset mtragun --k 5 --run \
  runs/mtragun/{last__bm25,last__dense,last__dense+rerank,last__hybrid+rerank}.jsonl \
  runs/mtragun/{llm_rewrite__dense+rerank,llm_rewrite__hybrid+rerank,chiq__dense+rerank}.jsonl \
  runs/mtragun_routes/{rule,llm_nohist,llm_nohist_rewrite,llm_hist,adaptive_rag,oracle}.jsonl
```

Ожидаются ответы 13 конфигураций по 332 задачам с qrels, включая 309 последующих ходов.

## Перенос Adaptive-RAG

Запустите после подготовки фиксированных стратегий на обоих датасетах. После исключения общих диалогов ожидается 581 ответ на MTRAG (507 последующих ходов) и 303 ответа на MTRAG-UN (283 последующих хода).

```bash
arag route --dataset mtrag --router adaptive_rag --train-dataset mtragun
arag answer --dataset mtrag --k 5 --run runs/mtrag_routes/adaptive_rag_from_mtragun.jsonl

arag route --dataset mtragun --router adaptive_rag --train-dataset mtrag
arag answer --dataset mtragun --k 5 --run runs/mtragun_routes/adaptive_rag_from_mtrag.jsonl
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

Для обновления таблиц по готовым JSONL достаточно блока со сводками. Если имеются только поисковые прогоны, начните с `arag answer`. В файлах опубликованного эксперимента оракул по 12 конфигурациям сохранён в `mtrag_routes/oracle_12.jsonl` и `mtragun_routes/oracle.jsonl`. Команды нового прогона используют имя `oracle_12` на обоих датасетах. При вызове `arag oracle` без `--strategies` учитываются все фиксированные прогоны, доступные на момент запуска.

Для пилота с отдельными результатами задайте `runs_dir` в копии конфигурации и используйте `arag --config <файл> <команда>`. Без флага `--overwrite` команда `run` пропускает существующие JSONL. Имена моделей в конфигурации — идентификаторы лабораторного API. Серверную версию модели и окружение имеет смысл фиксировать отдельно при повторении.

Для сопоставления задержек зафиксируйте одинаковые оборудование, сервер и параллелизм. `--workers 1` устанавливает последовательные вызовы на поддерживающих его этапах. Для эмбеддингов Adaptive-RAG задайте `llm.workers: 1` в конфигурации. Отдельный `cache_dir` исключает повторное использование старых времён. При смене корпуса или параметров индексации перестройте индексы. Для прямой оценки времени ответа измеряйте полный запрос от выбора стратегии до получения ответа. Показатели README рассчитаны по сохранённым длительностям этапов поиска.

## Повторный прогон с полной историей

Основной `config.yaml` передаёт всю доступную историю роутеру с историей, переписывателю, генератору и судье. `user_concat` объединяет все пользовательские реплики. `last` и роутеры без истории сохраняют свои определения. CHIQ начинает с полной истории и обрабатывает её по правилам стратегии. На каждый chat-вызов передаются `enable_thinking: true` и лимит 10 000 токенов генерации, включая reasoning. Поддержка thinking зависит от модели за лабораторным идентификатором.

Команды ниже рассчитаны на Bash или Zsh и настроенный `.env`. Они перезаписывают файлы в основном `runs/`. Флаг `--overwrite` нужен для фиксированного поиска. `route` и `answer` заменяют одноимённые файлы при запуске. У поиска 30 конфигураций на MTRAG и 24 на MTRAG-UN. Шесть вариантов `gold_rewrite` применяются только на MTRAG, где есть человеческие переформулировки.

```bash
(
  set -e
  source venv/bin/activate
  source .env
  arag llm-check
  arag index

  arag run --dataset mtrag --strategies all --overwrite
  arag run --dataset mtragun --strategies {last,user_concat,llm_rewrite,chiq}:{bm25,dense,hybrid}{,+rerank} --overwrite

  for ds in mtrag mtragun; do
    arag oracle --dataset "$ds" --strategies {last,llm_rewrite}:{bm25,dense,hybrid}{,+rerank}
    arag route --dataset "$ds" --router oracle
    mv "runs/${ds}_routes/oracle.jsonl" "runs/${ds}_routes/oracle_12.jsonl"

    arag oracle --dataset "$ds"
    for router in oracle oracle_cheap rule llm_nohist llm_nohist_rewrite llm_hist adaptive_rag; do
      arag route --dataset "$ds" --router "$router"
    done
    arag route --dataset "$ds" --router fixed --fixed llm_rewrite:dense+rerank
  done
  for strategy in last:bm25 last:dense last:hybrid+rerank; do
    arag route --dataset mtrag --router fixed --fixed "$strategy"
  done

  arag route --dataset mtrag --router adaptive_rag --train-dataset mtragun
  arag route --dataset mtragun --router adaptive_rag --train-dataset mtrag

  for ds in mtrag mtragun; do
    arag answer --dataset "$ds" --k 5 --run "runs/$ds/"*.jsonl "runs/${ds}_routes/"*.jsonl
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

На обоих датасетах `oracle_12` выбирает из одинаковых 12 конфигураций, а `oracle` и `oracle_cheap` учитывают расширенный набор. Ключ кэша chat-вызовов включает промпт, лимит генерации и параметры thinking, поэтому записи предыдущего режима не подменяют новые вызовы. Совпадающие эмбеддинги и оценки реранкера могут повторно использоваться из кэша. Сравнение с предыдущими таблицами показывает совместный эффект нового окна истории и режима моделей.
