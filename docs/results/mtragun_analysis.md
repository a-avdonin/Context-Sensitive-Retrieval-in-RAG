# MTRAG-UN — анализ фиксированных стратегий

Срез включает все ходы с qrels. Настройки формирования запросов приведены в [методике](../methodology.md#настройки-прогона).

Задач с qrels: 332. Метрика: `ndcg_cut_5`. Стратегии: `chiq:hybrid`, `llm_rewrite:hybrid+rerank`, `chiq:hybrid+rerank`, `llm_rewrite:dense+rerank`, `chiq:bm25+rerank`, `chiq:dense+rerank`, `chiq:bm25`, `chiq:dense`, `llm_rewrite:bm25+rerank`, `llm_rewrite:hybrid`, `llm_rewrite:dense`, `last:hybrid+rerank`, `last:dense+rerank`, `last:bm25+rerank`, `llm_rewrite:bm25`, `last:hybrid`, `last:dense`, `user_concat:hybrid`, `last:bm25`, `user_concat:bm25`, `user_concat:dense`, `user_concat:hybrid+rerank`, `user_concat:dense+rerank`, `user_concat:bm25+rerank`.

## 1. Состав датасета

### Домен

| Домен | задач | из них later | доля |
|---|---|---|---|
| govt | 105 | 101 | 0.316 |
| cloud | 86 | 81 | 0.259 |
| clapnq | 83 | 74 | 0.250 |
| fiqa | 58 | 53 | 0.175 |

### Номер хода пользователя

| Номер хода пользователя | задач | из них later | доля |
|---|---|---|---|
| 6+ | 107 | 107 | 0.322 |
| 2 | 67 | 67 | 0.202 |
| 3 | 53 | 53 | 0.160 |
| 5 | 43 | 43 | 0.130 |
| 4 | 39 | 39 | 0.117 |
| 1 | 23 | 0 | 0.069 |

### Multi-Turn

| Multi-Turn | задач | из них later | доля |
|---|---|---|---|
| Follow-up | 252 | 252 | 0.759 |
| Clarification | 57 | 57 | 0.172 |
| N/A | 23 | 0 | 0.069 |

### Answerability

| Answerability | задач | из них later | доля |
|---|---|---|---|
| ANSWERABLE | 285 | 271 | 0.858 |
| PARTIAL | 47 | 38 | 0.142 |

### Первая метка типа вопроса

| Первая метка типа вопроса | задач | из них later | доля |
|---|---|---|---|
| Explanation | 109 | 106 | 0.328 |
| Factoid | 75 | 67 | 0.226 |
| Composite | 34 | 33 | 0.102 |
| Summarization | 32 | 26 | 0.096 |
| Non-Question | 25 | 25 | 0.075 |
| Keyword | 19 | 19 | 0.057 |
| How-To | 17 | 15 | 0.051 |
| Opinion | 11 | 10 | 0.033 |
| Comparative | 10 | 8 | 0.030 |

Релевантных пассажей на запрос: среднее 2.56, распределение {1: 74, 2: 110, 3: 81, 4: 38, 5: 29} (5 = 5+).

## 2. Последний вопрос vs human rewrite (later turns)

Human rewrite есть у 0 из 309 later-задач; у остальных `gold_rewrite` = последний вопрос.

## 3. Качество стратегий по срезам (`ndcg_cut_5`)

### По `turn`

| turn | n | chiq:hybrid | llm_rewrite:hybrid+rerank | chiq:hybrid+rerank | llm_rewrite:dense+rerank | chiq:bm25+rerank | chiq:dense+rerank | chiq:bm25 | chiq:dense | llm_rewrite:bm25+rerank | llm_rewrite:hybrid | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | last:bm25+rerank | llm_rewrite:bm25 | last:hybrid | last:dense | user_concat:hybrid | last:bm25 | user_concat:bm25 | user_concat:dense | user_concat:hybrid+rerank | user_concat:dense+rerank | user_concat:bm25+rerank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 23 | 0.547 | 0.555 | 0.555 | 0.496 | 0.483 | 0.496 | 0.480 | 0.421 | 0.483 | 0.547 | 0.421 | 0.555 | 0.496 | 0.483 | 0.480 | 0.547 | 0.421 | 0.547 | 0.480 | 0.480 | 0.421 | 0.555 | 0.496 | 0.483 |
| 2 | 67 | 0.496 | 0.511 | 0.499 | 0.497 | 0.495 | 0.481 | 0.527 | 0.447 | 0.490 | 0.486 | 0.431 | 0.384 | 0.369 | 0.337 | 0.439 | 0.293 | 0.265 | 0.457 | 0.282 | 0.399 | 0.389 | 0.420 | 0.420 | 0.406 |
| 3 | 53 | 0.599 | 0.520 | 0.591 | 0.516 | 0.590 | 0.587 | 0.545 | 0.526 | 0.490 | 0.478 | 0.459 | 0.385 | 0.367 | 0.350 | 0.358 | 0.365 | 0.329 | 0.386 | 0.245 | 0.288 | 0.296 | 0.312 | 0.308 | 0.323 |
| 4 | 39 | 0.532 | 0.423 | 0.379 | 0.419 | 0.368 | 0.381 | 0.415 | 0.511 | 0.431 | 0.449 | 0.431 | 0.480 | 0.456 | 0.469 | 0.363 | 0.403 | 0.379 | 0.254 | 0.319 | 0.228 | 0.185 | 0.146 | 0.137 | 0.130 |
| 5 | 43 | 0.543 | 0.490 | 0.557 | 0.491 | 0.550 | 0.521 | 0.510 | 0.499 | 0.458 | 0.445 | 0.469 | 0.410 | 0.376 | 0.391 | 0.354 | 0.324 | 0.311 | 0.252 | 0.262 | 0.250 | 0.211 | 0.136 | 0.132 | 0.136 |
| 6+ | 107 | 0.489 | 0.523 | 0.468 | 0.513 | 0.457 | 0.470 | 0.447 | 0.442 | 0.457 | 0.437 | 0.465 | 0.465 | 0.454 | 0.418 | 0.388 | 0.424 | 0.423 | 0.146 | 0.303 | 0.125 | 0.097 | 0.032 | 0.040 | 0.038 |

### По `domain`

| domain | n | chiq:hybrid | llm_rewrite:hybrid+rerank | chiq:hybrid+rerank | llm_rewrite:dense+rerank | chiq:bm25+rerank | chiq:dense+rerank | chiq:bm25 | chiq:dense | llm_rewrite:bm25+rerank | llm_rewrite:hybrid | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | last:bm25+rerank | llm_rewrite:bm25 | last:hybrid | last:dense | user_concat:hybrid | last:bm25 | user_concat:bm25 | user_concat:dense | user_concat:hybrid+rerank | user_concat:dense+rerank | user_concat:bm25+rerank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clapnq | 83 | 0.630 | 0.610 | 0.618 | 0.612 | 0.594 | 0.613 | 0.577 | 0.600 | 0.517 | 0.524 | 0.614 | 0.476 | 0.455 | 0.397 | 0.427 | 0.382 | 0.427 | 0.382 | 0.294 | 0.304 | 0.333 | 0.294 | 0.292 | 0.268 |
| cloud | 86 | 0.478 | 0.497 | 0.479 | 0.472 | 0.459 | 0.444 | 0.441 | 0.447 | 0.466 | 0.420 | 0.387 | 0.473 | 0.429 | 0.428 | 0.383 | 0.336 | 0.328 | 0.315 | 0.312 | 0.297 | 0.208 | 0.229 | 0.214 | 0.235 |
| fiqa | 58 | 0.370 | 0.344 | 0.325 | 0.335 | 0.309 | 0.314 | 0.302 | 0.335 | 0.318 | 0.336 | 0.305 | 0.341 | 0.320 | 0.301 | 0.230 | 0.296 | 0.290 | 0.218 | 0.191 | 0.148 | 0.148 | 0.105 | 0.106 | 0.102 |
| govt | 105 | 0.563 | 0.522 | 0.524 | 0.510 | 0.530 | 0.525 | 0.551 | 0.462 | 0.513 | 0.522 | 0.454 | 0.428 | 0.428 | 0.427 | 0.464 | 0.465 | 0.360 | 0.273 | 0.349 | 0.254 | 0.228 | 0.211 | 0.213 | 0.210 |

### По `multi_turn`

| multi_turn | n | chiq:hybrid | llm_rewrite:hybrid+rerank | chiq:hybrid+rerank | llm_rewrite:dense+rerank | chiq:bm25+rerank | chiq:dense+rerank | chiq:bm25 | chiq:dense | llm_rewrite:bm25+rerank | llm_rewrite:hybrid | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | last:bm25+rerank | llm_rewrite:bm25 | last:hybrid | last:dense | user_concat:hybrid | last:bm25 | user_concat:bm25 | user_concat:dense | user_concat:hybrid+rerank | user_concat:dense+rerank | user_concat:bm25+rerank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Clarification | 57 | 0.566 | 0.559 | 0.521 | 0.556 | 0.509 | 0.536 | 0.551 | 0.470 | 0.519 | 0.481 | 0.483 | 0.377 | 0.354 | 0.374 | 0.405 | 0.347 | 0.271 | 0.324 | 0.260 | 0.239 | 0.240 | 0.185 | 0.207 | 0.177 |
| Follow-up | 252 | 0.513 | 0.490 | 0.492 | 0.481 | 0.485 | 0.478 | 0.471 | 0.475 | 0.455 | 0.452 | 0.446 | 0.440 | 0.423 | 0.395 | 0.382 | 0.374 | 0.369 | 0.274 | 0.290 | 0.243 | 0.217 | 0.195 | 0.190 | 0.195 |
| N/A | 23 | 0.547 | 0.555 | 0.555 | 0.496 | 0.483 | 0.496 | 0.480 | 0.421 | 0.483 | 0.547 | 0.421 | 0.555 | 0.496 | 0.483 | 0.480 | 0.547 | 0.421 | 0.547 | 0.480 | 0.480 | 0.421 | 0.555 | 0.496 | 0.483 |

### По `answerability`

| answerability | n | chiq:hybrid | llm_rewrite:hybrid+rerank | chiq:hybrid+rerank | llm_rewrite:dense+rerank | chiq:bm25+rerank | chiq:dense+rerank | chiq:bm25 | chiq:dense | llm_rewrite:bm25+rerank | llm_rewrite:hybrid | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | last:bm25+rerank | llm_rewrite:bm25 | last:hybrid | last:dense | user_concat:hybrid | last:bm25 | user_concat:bm25 | user_concat:dense | user_concat:hybrid+rerank | user_concat:dense+rerank | user_concat:bm25+rerank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ANSWERABLE | 285 | 0.531 | 0.514 | 0.510 | 0.505 | 0.499 | 0.497 | 0.494 | 0.489 | 0.477 | 0.464 | 0.462 | 0.446 | 0.427 | 0.408 | 0.386 | 0.388 | 0.358 | 0.303 | 0.296 | 0.257 | 0.239 | 0.221 | 0.215 | 0.215 |
| PARTIAL | 47 | 0.479 | 0.461 | 0.449 | 0.434 | 0.430 | 0.438 | 0.433 | 0.357 | 0.409 | 0.461 | 0.381 | 0.380 | 0.348 | 0.338 | 0.434 | 0.339 | 0.342 | 0.294 | 0.310 | 0.274 | 0.211 | 0.198 | 0.208 | 0.191 |

### По `question_type` (первая метка)

| question_type | n | chiq:hybrid | llm_rewrite:hybrid+rerank | chiq:hybrid+rerank | llm_rewrite:dense+rerank | chiq:bm25+rerank | chiq:dense+rerank | chiq:bm25 | chiq:dense | llm_rewrite:bm25+rerank | llm_rewrite:hybrid | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | last:bm25+rerank | llm_rewrite:bm25 | last:hybrid | last:dense | user_concat:hybrid | last:bm25 | user_concat:bm25 | user_concat:dense | user_concat:hybrid+rerank | user_concat:dense+rerank | user_concat:bm25+rerank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Comparative | 10 | 0.456 | 0.529 | 0.541 | 0.472 | 0.565 | 0.433 | 0.545 | 0.495 | 0.506 | 0.399 | 0.446 | 0.544 | 0.461 | 0.469 | 0.394 | 0.288 | 0.368 | 0.297 | 0.339 | 0.271 | 0.268 | 0.152 | 0.143 | 0.150 |
| Composite | 34 | 0.605 | 0.553 | 0.577 | 0.534 | 0.561 | 0.567 | 0.569 | 0.525 | 0.543 | 0.526 | 0.504 | 0.452 | 0.460 | 0.464 | 0.418 | 0.473 | 0.374 | 0.329 | 0.376 | 0.276 | 0.297 | 0.288 | 0.266 | 0.278 |
| Explanation | 109 | 0.525 | 0.532 | 0.531 | 0.519 | 0.517 | 0.525 | 0.476 | 0.500 | 0.500 | 0.471 | 0.469 | 0.478 | 0.462 | 0.436 | 0.406 | 0.407 | 0.388 | 0.286 | 0.315 | 0.247 | 0.217 | 0.210 | 0.213 | 0.206 |
| Factoid | 75 | 0.513 | 0.526 | 0.516 | 0.507 | 0.498 | 0.497 | 0.525 | 0.465 | 0.460 | 0.474 | 0.447 | 0.395 | 0.350 | 0.343 | 0.384 | 0.296 | 0.321 | 0.341 | 0.238 | 0.338 | 0.272 | 0.248 | 0.256 | 0.232 |
| How-To | 17 | 0.473 | 0.528 | 0.491 | 0.451 | 0.478 | 0.431 | 0.481 | 0.430 | 0.454 | 0.463 | 0.460 | 0.438 | 0.360 | 0.406 | 0.427 | 0.413 | 0.370 | 0.180 | 0.280 | 0.176 | 0.148 | 0.182 | 0.102 | 0.160 |
| Keyword | 19 | 0.453 | 0.291 | 0.314 | 0.319 | 0.333 | 0.337 | 0.375 | 0.415 | 0.203 | 0.204 | 0.257 | 0.371 | 0.353 | 0.320 | 0.216 | 0.222 | 0.264 | 0.171 | 0.182 | 0.128 | 0.161 | 0.074 | 0.074 | 0.063 |
| Non-Question | 25 | 0.501 | 0.493 | 0.436 | 0.515 | 0.430 | 0.439 | 0.430 | 0.482 | 0.431 | 0.428 | 0.465 | 0.377 | 0.381 | 0.289 | 0.381 | 0.325 | 0.340 | 0.268 | 0.256 | 0.213 | 0.228 | 0.176 | 0.178 | 0.176 |
| Opinion | 11 | 0.446 | 0.239 | 0.282 | 0.230 | 0.297 | 0.293 | 0.221 | 0.315 | 0.253 | 0.301 | 0.346 | 0.308 | 0.310 | 0.284 | 0.217 | 0.425 | 0.320 | 0.272 | 0.208 | 0.133 | 0.113 | 0.141 | 0.124 | 0.195 |
| Summarization | 32 | 0.595 | 0.536 | 0.512 | 0.557 | 0.487 | 0.509 | 0.519 | 0.416 | 0.548 | 0.607 | 0.477 | 0.472 | 0.484 | 0.470 | 0.496 | 0.532 | 0.378 | 0.411 | 0.430 | 0.297 | 0.271 | 0.284 | 0.291 | 0.284 |

### По `dependent` (эвристика RuleRouter: later-ход с местоимением, короткий или без вопроса; first_turn — первый ход)

| dependent | n | chiq:hybrid | llm_rewrite:hybrid+rerank | chiq:hybrid+rerank | llm_rewrite:dense+rerank | chiq:bm25+rerank | chiq:dense+rerank | chiq:bm25 | chiq:dense | llm_rewrite:bm25+rerank | llm_rewrite:hybrid | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | last:bm25+rerank | llm_rewrite:bm25 | last:hybrid | last:dense | user_concat:hybrid | last:bm25 | user_concat:bm25 | user_concat:dense | user_concat:hybrid+rerank | user_concat:dense+rerank | user_concat:bm25+rerank |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| False | 143 | 0.551 | 0.540 | 0.547 | 0.528 | 0.536 | 0.540 | 0.495 | 0.510 | 0.507 | 0.497 | 0.483 | 0.534 | 0.509 | 0.497 | 0.418 | 0.474 | 0.437 | 0.283 | 0.363 | 0.254 | 0.218 | 0.202 | 0.207 | 0.204 |
| True | 166 | 0.498 | 0.471 | 0.454 | 0.467 | 0.450 | 0.444 | 0.478 | 0.444 | 0.432 | 0.423 | 0.427 | 0.336 | 0.325 | 0.301 | 0.359 | 0.278 | 0.277 | 0.283 | 0.217 | 0.233 | 0.224 | 0.185 | 0.182 | 0.182 |
| first_turn | 23 | 0.547 | 0.555 | 0.555 | 0.496 | 0.483 | 0.496 | 0.480 | 0.421 | 0.483 | 0.547 | 0.421 | 0.555 | 0.496 | 0.483 | 0.480 | 0.547 | 0.421 | 0.547 | 0.480 | 0.480 | 0.421 | 0.555 | 0.496 | 0.483 |

## 4. Оракул

Unsolvable — доля запросов, где ни одна стратегия не дала ненулевой метрики.

| срез | n | unsolvable (deployable) | unsolvable (+gold) | oracle deployable | oracle +gold |
|---|---|---|---|---|---|
| domain=clapnq | 83 | 0.036 | 0.036 | 0.801 | 0.801 |
| domain=cloud | 86 | 0.070 | 0.070 | 0.779 | 0.779 |
| domain=fiqa | 58 | 0.069 | 0.069 | 0.680 | 0.680 |
| domain=govt | 105 | 0.010 | 0.010 | 0.839 | 0.839 |
| turn=1 | 23 | 0.000 | 0.000 | 0.773 | 0.773 |
| turn=2 | 67 | 0.015 | 0.015 | 0.811 | 0.811 |
| turn=3 | 53 | 0.019 | 0.019 | 0.819 | 0.819 |
| turn=4 | 39 | 0.103 | 0.103 | 0.724 | 0.724 |
| turn=5 | 43 | 0.070 | 0.070 | 0.761 | 0.761 |
| turn=6+ | 107 | 0.047 | 0.047 | 0.790 | 0.790 |
