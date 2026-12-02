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

Основной блок строит 30 фиксированных стратегий и 13 route-файлов на MTRAG, 24 и 10 на MTRAG-UN. [Каскады](#каскад-с-выборочным-chiq) и [выбор ретривера](#rule-based-с-выбором-ретривера) добавляют ещё по пять route-файлов к каждому датасету. Шесть вариантов `gold_rewrite` применяются на MTRAG, где есть человеческие переформулировки. `oracle_12` выбирает из одинаковых 12 конфигураций, а `oracle` и `oracle_cheap` учитывают расширенный набор.

Ключ кэша chat-вызовов включает промпт, температуру, лимит генерации и параметры thinking. Совпадающие эмбеддинги и оценки реранкера могут повторно использоваться из кэша. Совпадающие вызовы генерации и судьи повторно используются внутри этапа оценки.

## Калибровка судьи

Исторические калибровки находятся в [v1](results/judge_calibration_qwen.md) и [v2](results/judge_calibration_qwen_v2.md). Для новой калибровки в условиях опубликованной оценки ответов используйте обычный `config.yaml` из `cd5c74f` и отдельный файл результата:

```bash
source .env
arag judge-calibrate --out runs/judge_calibration_full_history.md
```

## Каскад с выборочным CHIQ

Для эксперимента нужны сохранённые `llm_rewrite:hybrid+rerank` и `chiq:hybrid` на обоих датасетах. Команды переиспользуют эти выдачи. `llm_chiq` вызывает модель для решения о подключении CHIQ, а `arag answer` генерирует и оценивает ответы по итоговым пассажам. [Результаты поисковой проверки](results/mtragun.md#каскад-с-выборочным-chiq)

```bash
source venv/bin/activate
source .env

arag route --dataset mtrag --router chiq_random --chiq-rate 0.517037037
arag route --dataset mtragun --router chiq_random --chiq-rate 0.488673139

for ds in mtrag mtragun; do
  arag route --dataset "$ds" --router chiq_ridge
  arag route --dataset "$ds" --router chiq_always
  arag route --dataset "$ds" --router llm_chiq
  arag answer --dataset "$ds" --k 5 --run \
    "runs/${ds}_routes/chiq_ridge.jsonl" "runs/${ds}_routes/llm_chiq.jsonl" \
    "runs/${ds}_routes/chiq_random.jsonl" "runs/${ds}_routes/chiq_always.jsonl"
  arag routes-summary --dataset "$ds" --slice later_turns
  case "$ds" in
    mtrag)   chiq_baseline='chiq:dense+rerank' ;;
    mtragun) chiq_baseline='chiq:hybrid' ;;
  esac
  for baseline in "$chiq_baseline" route/adaptive_rag; do
    arag significance --dataset "$ds" --slice later_turns --baseline "$baseline"
    arag answers-summary --dataset "$ds" --slice later_turns --baseline "$baseline"
    arag answers-summary --dataset "$ds" --slice later_turns --baseline "$baseline" --metric completeness
  done
done
```

Указанные доли случайного выбора дают столько же вызовов CHIQ, сколько регрессия при стандартном пороге. Если меняете порог или сравниваете со своим `llm_chiq`, подставьте фактическую долю из столбца `chiq_rate`. Для `llm_chiq` доля определяется решениями модели. Время поиска в этом эксперименте рассчитано по длительностям сохранённых этапов и добавленной стоимости решения роутера.

## Rule-based с выбором ретривера

Для сравнения с `rule` используйте те же сохранённые прогоны `last` и `llm_rewrite` для BM25 и dense с реранкером. При наличии всех четырёх выдач `route` работает локально. [Правило выбора](methodology.md#роутеры-этап-4)

```bash
for ds in mtrag mtragun; do
  arag route --dataset "$ds" --router rule_bm25_dense
  arag answer --dataset "$ds" --k 5 --run "runs/${ds}_routes/rule_bm25_dense.jsonl"
  arag routes-summary --dataset "$ds" --slice later_turns
  arag significance --dataset "$ds" --slice later_turns --baseline route/rule
  arag answers-summary --dataset "$ds" --slice later_turns --baseline route/rule
done
```

## Сравнение окон истории

Команды ниже запускаются из корня проекта в Bash или Zsh. Поисковые стадии используют настройки из `281ccd0` во всех окнах. Решение каскада `llm_chiq` использует текущий `config.yaml` (настройки `cd5c74f`). Общие контрольные стратегии — `last` и, на MTRAG, `gold_rewrite`. [Протокол эксперимента](methodology.md#окно-истории-в-поиске)

```bash
(
  set -e
  source venv/bin/activate
  source .env

  search_cfg=$(mktemp)
  trap 'rm -f -- "$search_cfg"' EXIT
  git show 281ccd0:config.yaml > "$search_cfg"

  search() { arag --config "$search_cfg" --history-window "$window" "$@"; }

  for window in 0 6 all; do
    search run --dataset mtrag --strategies all
    search run --dataset mtragun --strategies \
      {last,user_concat,llm_rewrite,chiq}:{bm25,dense,hybrid}{,+rerank}

    for ds in mtrag mtragun; do
      search oracle --dataset "$ds" --strategies \
        {last,llm_rewrite}:{bm25,dense,hybrid}{,+rerank}
      search route --dataset "$ds" --router oracle
      route_dir="runs/history/$window/${ds}_routes"
      mv "$route_dir/oracle.jsonl" "$route_dir/oracle_12.jsonl"

      search oracle --dataset "$ds"
      for router in oracle oracle_cheap rule rule_bm25_dense \
                    llm_nohist llm_nohist_rewrite llm_hist adaptive_rag \
                    chiq_ridge chiq_random chiq_always; do
        search route --dataset "$ds" --router "$router"
      done

      arag --history-window "$window" route --dataset "$ds" --router llm_chiq
    done

    search route --dataset mtrag --router adaptive_rag --train-dataset mtragun
    search route --dataset mtragun --router adaptive_rag --train-dataset mtrag
  done

  arag history-summary --dataset mtrag
  arag history-summary --dataset mtragun
)
```

В каждом окне ожидаются 30 фиксированных поисковых прогонов и 14 маршрутов на MTRAG, 24 и 14 на MTRAG-UN. Используются отдельные каталоги `runs/history/{0,6,all}/`. Сводки по основному срезу и ходам с историей длиннее шести реплик пишутся в `runs/history/mtrag_summary.csv` и `runs/history/mtragun_summary.csv`. Повторный запуск переиспользует фиксированные прогоны. Для пересчёта фиксированного поиска добавьте `--overwrite`. [Результаты](results/history.md)
