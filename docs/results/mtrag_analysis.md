# MTRAG — анализ фиксированных стратегий

Срез включает все ходы с qrels. Настройки формирования запросов приведены в [методике](../methodology.md#настройки-прогона).

Задач с qrels: 777. Метрика: `ndcg_cut_5`. Стратегии: `llm_rewrite:dense+rerank`, `llm_rewrite:hybrid+rerank`, `chiq:dense+rerank`, `chiq:hybrid+rerank`, `gold_rewrite:hybrid+rerank`, `gold_rewrite:dense+rerank`, `chiq:bm25+rerank`, `chiq:hybrid`, `llm_rewrite:bm25+rerank`, `chiq:dense`, `llm_rewrite:dense`, `last:hybrid+rerank`, `last:dense+rerank`, `gold_rewrite:bm25+rerank`, `gold_rewrite:dense`, `llm_rewrite:hybrid`, `last:bm25+rerank`, `last:dense`, `chiq:bm25`, `gold_rewrite:hybrid`, `last:hybrid`, `llm_rewrite:bm25`, `gold_rewrite:bm25`, `user_concat:hybrid+rerank`, `user_concat:dense+rerank`, `last:bm25`, `user_concat:dense`, `user_concat:hybrid`, `user_concat:bm25+rerank`, `user_concat:bm25`.

## 1. Состав датасета

### Домен

| Домен | задач | из них later | доля |
|---|---|---|---|
| clapnq | 208 | 180 | 0.268 |
| govt | 201 | 176 | 0.259 |
| cloud | 188 | 163 | 0.242 |
| fiqa | 180 | 156 | 0.232 |

### Номер хода пользователя

| Номер хода пользователя | задач | из них later | доля |
|---|---|---|---|
| 6+ | 271 | 271 | 0.349 |
| 2 | 106 | 106 | 0.136 |
| 3 | 103 | 103 | 0.133 |
| 1 | 102 | 0 | 0.131 |
| 4 | 99 | 99 | 0.127 |
| 5 | 96 | 96 | 0.124 |

### Multi-Turn

| Multi-Turn | задач | из них later | доля |
|---|---|---|---|
| Follow-up | 574 | 574 | 0.739 |
| N/A | 102 | 0 | 0.131 |
| Clarification | 101 | 101 | 0.130 |

### Answerability

| Answerability | задач | из них later | доля |
|---|---|---|---|
| ANSWERABLE | 709 | 620 | 0.912 |
| PARTIAL | 68 | 55 | 0.088 |

### Первая метка типа вопроса

| Первая метка типа вопроса | задач | из них later | доля |
|---|---|---|---|
| Factoid | 220 | 187 | 0.283 |
| Explanation | 134 | 119 | 0.172 |
| Summarization | 90 | 79 | 0.116 |
| How-To | 77 | 61 | 0.099 |
| Keyword | 57 | 55 | 0.073 |
| Opinion | 50 | 47 | 0.064 |
| Composite | 47 | 41 | 0.060 |
| Non-Question | 46 | 46 | 0.059 |
| Comparative | 44 | 31 | 0.057 |
| Troubleshooting | 12 | 9 | 0.015 |

Релевантных пассажей на запрос: среднее 2.74, распределение {1: 106, 2: 265, 3: 243, 4: 96, 5: 67} (5 = 5+).

## 2. Последний вопрос vs human rewrite (later turns)

Human rewrite есть у 675 из 675 later-задач; у остальных `gold_rewrite` = последний вопрос.

| показатель | значение |
|---|---|
| rewrite совпадает с вопросом | 0.121 |
| длина вопроса, слов | 8.316 |
| длина rewrite, слов | 9.776 |
| Jaccard контентных токенов | 0.510 |
| дефицит: доля токенов rewrite, которых нет в вопросе | 0.406 |
| из недостающих токенов есть в истории (все реплики) | 0.539 |
| из недостающих токенов есть в репликах пользователя | 0.332 |

## 3. Качество стратегий по срезам (`ndcg_cut_5`)

### По `turn`

| turn | n | llm_rewrite:dense+rerank | llm_rewrite:hybrid+rerank | chiq:dense+rerank | chiq:hybrid+rerank | gold_rewrite:hybrid+rerank | gold_rewrite:dense+rerank | chiq:bm25+rerank | chiq:hybrid | llm_rewrite:bm25+rerank | chiq:dense | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | gold_rewrite:bm25+rerank | gold_rewrite:dense | llm_rewrite:hybrid | last:bm25+rerank | last:dense | chiq:bm25 | gold_rewrite:hybrid | last:hybrid | llm_rewrite:bm25 | gold_rewrite:bm25 | user_concat:hybrid+rerank | user_concat:dense+rerank | last:bm25 | user_concat:dense | user_concat:hybrid | user_concat:bm25+rerank | user_concat:bm25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 102 | 0.620 | 0.623 | 0.620 | 0.623 | 0.623 | 0.620 | 0.562 | 0.473 | 0.562 | 0.499 | 0.499 | 0.623 | 0.620 | 0.562 | 0.499 | 0.473 | 0.562 | 0.499 | 0.335 | 0.473 | 0.473 | 0.335 | 0.335 | 0.623 | 0.620 | 0.335 | 0.499 | 0.473 | 0.562 | 0.335 |
| 2 | 106 | 0.491 | 0.501 | 0.482 | 0.511 | 0.445 | 0.445 | 0.498 | 0.459 | 0.471 | 0.422 | 0.434 | 0.386 | 0.377 | 0.416 | 0.386 | 0.370 | 0.360 | 0.367 | 0.399 | 0.348 | 0.320 | 0.296 | 0.278 | 0.402 | 0.402 | 0.203 | 0.375 | 0.363 | 0.390 | 0.277 |
| 3 | 103 | 0.432 | 0.432 | 0.410 | 0.387 | 0.404 | 0.401 | 0.375 | 0.396 | 0.370 | 0.385 | 0.387 | 0.336 | 0.340 | 0.360 | 0.363 | 0.318 | 0.298 | 0.308 | 0.317 | 0.307 | 0.272 | 0.222 | 0.222 | 0.192 | 0.207 | 0.185 | 0.208 | 0.201 | 0.175 | 0.156 |
| 4 | 99 | 0.380 | 0.380 | 0.398 | 0.387 | 0.378 | 0.377 | 0.388 | 0.412 | 0.362 | 0.382 | 0.354 | 0.376 | 0.382 | 0.333 | 0.338 | 0.329 | 0.317 | 0.300 | 0.342 | 0.299 | 0.273 | 0.245 | 0.195 | 0.123 | 0.126 | 0.158 | 0.175 | 0.157 | 0.122 | 0.151 |
| 5 | 96 | 0.388 | 0.384 | 0.371 | 0.362 | 0.373 | 0.362 | 0.350 | 0.329 | 0.337 | 0.348 | 0.373 | 0.368 | 0.370 | 0.305 | 0.342 | 0.309 | 0.317 | 0.308 | 0.289 | 0.252 | 0.269 | 0.234 | 0.194 | 0.071 | 0.066 | 0.207 | 0.077 | 0.100 | 0.068 | 0.099 |
| 6+ | 271 | 0.378 | 0.372 | 0.356 | 0.358 | 0.349 | 0.347 | 0.352 | 0.353 | 0.334 | 0.351 | 0.344 | 0.328 | 0.322 | 0.312 | 0.303 | 0.291 | 0.266 | 0.286 | 0.286 | 0.270 | 0.236 | 0.194 | 0.167 | 0.060 | 0.054 | 0.157 | 0.058 | 0.073 | 0.056 | 0.073 |

### По `domain`

| domain | n | llm_rewrite:dense+rerank | llm_rewrite:hybrid+rerank | chiq:dense+rerank | chiq:hybrid+rerank | gold_rewrite:hybrid+rerank | gold_rewrite:dense+rerank | chiq:bm25+rerank | chiq:hybrid | llm_rewrite:bm25+rerank | chiq:dense | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | gold_rewrite:bm25+rerank | gold_rewrite:dense | llm_rewrite:hybrid | last:bm25+rerank | last:dense | chiq:bm25 | gold_rewrite:hybrid | last:hybrid | llm_rewrite:bm25 | gold_rewrite:bm25 | user_concat:hybrid+rerank | user_concat:dense+rerank | last:bm25 | user_concat:dense | user_concat:hybrid | user_concat:bm25+rerank | user_concat:bm25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clapnq | 208 | 0.520 | 0.507 | 0.532 | 0.516 | 0.477 | 0.476 | 0.509 | 0.472 | 0.462 | 0.516 | 0.498 | 0.432 | 0.437 | 0.426 | 0.466 | 0.410 | 0.385 | 0.398 | 0.388 | 0.378 | 0.340 | 0.282 | 0.250 | 0.224 | 0.225 | 0.206 | 0.242 | 0.219 | 0.222 | 0.181 |
| cloud | 188 | 0.392 | 0.411 | 0.367 | 0.384 | 0.370 | 0.359 | 0.361 | 0.326 | 0.362 | 0.306 | 0.302 | 0.411 | 0.393 | 0.329 | 0.275 | 0.281 | 0.335 | 0.296 | 0.271 | 0.261 | 0.274 | 0.219 | 0.188 | 0.171 | 0.169 | 0.194 | 0.132 | 0.170 | 0.164 | 0.149 |
| fiqa | 180 | 0.338 | 0.326 | 0.325 | 0.327 | 0.344 | 0.347 | 0.294 | 0.298 | 0.282 | 0.308 | 0.305 | 0.286 | 0.292 | 0.289 | 0.290 | 0.261 | 0.233 | 0.282 | 0.196 | 0.236 | 0.200 | 0.146 | 0.144 | 0.156 | 0.154 | 0.108 | 0.161 | 0.145 | 0.136 | 0.081 |
| govt | 201 | 0.470 | 0.472 | 0.448 | 0.442 | 0.445 | 0.442 | 0.445 | 0.461 | 0.442 | 0.404 | 0.425 | 0.408 | 0.405 | 0.412 | 0.382 | 0.380 | 0.373 | 0.343 | 0.405 | 0.365 | 0.343 | 0.306 | 0.280 | 0.269 | 0.271 | 0.269 | 0.241 | 0.242 | 0.244 | 0.217 |

### По `multi_turn`

| multi_turn | n | llm_rewrite:dense+rerank | llm_rewrite:hybrid+rerank | chiq:dense+rerank | chiq:hybrid+rerank | gold_rewrite:hybrid+rerank | gold_rewrite:dense+rerank | chiq:bm25+rerank | chiq:hybrid | llm_rewrite:bm25+rerank | chiq:dense | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | gold_rewrite:bm25+rerank | gold_rewrite:dense | llm_rewrite:hybrid | last:bm25+rerank | last:dense | chiq:bm25 | gold_rewrite:hybrid | last:hybrid | llm_rewrite:bm25 | gold_rewrite:bm25 | user_concat:hybrid+rerank | user_concat:dense+rerank | last:bm25 | user_concat:dense | user_concat:hybrid | user_concat:bm25+rerank | user_concat:bm25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Clarification | 101 | 0.413 | 0.415 | 0.393 | 0.380 | 0.382 | 0.368 | 0.373 | 0.399 | 0.369 | 0.370 | 0.369 | 0.269 | 0.275 | 0.340 | 0.310 | 0.355 | 0.245 | 0.230 | 0.315 | 0.277 | 0.199 | 0.257 | 0.216 | 0.127 | 0.125 | 0.142 | 0.160 | 0.158 | 0.122 | 0.131 |
| Follow-up | 574 | 0.405 | 0.402 | 0.392 | 0.393 | 0.380 | 0.379 | 0.385 | 0.379 | 0.365 | 0.372 | 0.370 | 0.366 | 0.362 | 0.337 | 0.341 | 0.309 | 0.310 | 0.320 | 0.317 | 0.292 | 0.277 | 0.222 | 0.198 | 0.147 | 0.148 | 0.182 | 0.149 | 0.153 | 0.141 | 0.133 |
| N/A | 102 | 0.620 | 0.623 | 0.620 | 0.623 | 0.623 | 0.620 | 0.562 | 0.473 | 0.562 | 0.499 | 0.499 | 0.623 | 0.620 | 0.562 | 0.499 | 0.473 | 0.562 | 0.499 | 0.335 | 0.473 | 0.473 | 0.335 | 0.335 | 0.623 | 0.620 | 0.335 | 0.499 | 0.473 | 0.562 | 0.335 |

### По `answerability`

| answerability | n | llm_rewrite:dense+rerank | llm_rewrite:hybrid+rerank | chiq:dense+rerank | chiq:hybrid+rerank | gold_rewrite:hybrid+rerank | gold_rewrite:dense+rerank | chiq:bm25+rerank | chiq:hybrid | llm_rewrite:bm25+rerank | chiq:dense | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | gold_rewrite:bm25+rerank | gold_rewrite:dense | llm_rewrite:hybrid | last:bm25+rerank | last:dense | chiq:bm25 | gold_rewrite:hybrid | last:hybrid | llm_rewrite:bm25 | gold_rewrite:bm25 | user_concat:hybrid+rerank | user_concat:dense+rerank | last:bm25 | user_concat:dense | user_concat:hybrid | user_concat:bm25+rerank | user_concat:bm25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ANSWERABLE | 709 | 0.440 | 0.440 | 0.425 | 0.425 | 0.419 | 0.415 | 0.411 | 0.398 | 0.397 | 0.395 | 0.395 | 0.400 | 0.396 | 0.370 | 0.366 | 0.338 | 0.343 | 0.345 | 0.321 | 0.315 | 0.299 | 0.240 | 0.216 | 0.204 | 0.204 | 0.199 | 0.190 | 0.193 | 0.191 | 0.158 |
| PARTIAL | 68 | 0.376 | 0.359 | 0.392 | 0.383 | 0.345 | 0.342 | 0.364 | 0.345 | 0.331 | 0.316 | 0.304 | 0.249 | 0.260 | 0.335 | 0.268 | 0.319 | 0.243 | 0.200 | 0.298 | 0.294 | 0.217 | 0.253 | 0.239 | 0.243 | 0.235 | 0.173 | 0.262 | 0.230 | 0.220 | 0.171 |

### По `question_type` (первая метка)

| question_type | n | llm_rewrite:dense+rerank | llm_rewrite:hybrid+rerank | chiq:dense+rerank | chiq:hybrid+rerank | gold_rewrite:hybrid+rerank | gold_rewrite:dense+rerank | chiq:bm25+rerank | chiq:hybrid | llm_rewrite:bm25+rerank | chiq:dense | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | gold_rewrite:bm25+rerank | gold_rewrite:dense | llm_rewrite:hybrid | last:bm25+rerank | last:dense | chiq:bm25 | gold_rewrite:hybrid | last:hybrid | llm_rewrite:bm25 | gold_rewrite:bm25 | user_concat:hybrid+rerank | user_concat:dense+rerank | last:bm25 | user_concat:dense | user_concat:hybrid | user_concat:bm25+rerank | user_concat:bm25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Comparative | 44 | 0.491 | 0.492 | 0.451 | 0.468 | 0.477 | 0.451 | 0.427 | 0.427 | 0.456 | 0.429 | 0.407 | 0.436 | 0.446 | 0.411 | 0.416 | 0.389 | 0.366 | 0.361 | 0.318 | 0.336 | 0.303 | 0.265 | 0.251 | 0.269 | 0.268 | 0.199 | 0.214 | 0.285 | 0.244 | 0.231 |
| Composite | 47 | 0.545 | 0.544 | 0.558 | 0.564 | 0.525 | 0.524 | 0.539 | 0.474 | 0.464 | 0.490 | 0.529 | 0.499 | 0.495 | 0.398 | 0.473 | 0.395 | 0.378 | 0.468 | 0.387 | 0.370 | 0.348 | 0.275 | 0.223 | 0.242 | 0.246 | 0.242 | 0.283 | 0.251 | 0.242 | 0.171 |
| Explanation | 134 | 0.384 | 0.395 | 0.354 | 0.365 | 0.401 | 0.387 | 0.353 | 0.355 | 0.355 | 0.362 | 0.384 | 0.387 | 0.364 | 0.356 | 0.342 | 0.288 | 0.336 | 0.310 | 0.285 | 0.308 | 0.267 | 0.201 | 0.188 | 0.167 | 0.159 | 0.167 | 0.150 | 0.145 | 0.164 | 0.138 |
| Factoid | 220 | 0.484 | 0.478 | 0.488 | 0.482 | 0.422 | 0.420 | 0.465 | 0.414 | 0.427 | 0.429 | 0.422 | 0.381 | 0.368 | 0.396 | 0.377 | 0.360 | 0.343 | 0.338 | 0.333 | 0.311 | 0.289 | 0.262 | 0.222 | 0.232 | 0.228 | 0.197 | 0.236 | 0.217 | 0.221 | 0.163 |
| How-To | 77 | 0.359 | 0.360 | 0.421 | 0.411 | 0.360 | 0.373 | 0.411 | 0.363 | 0.328 | 0.356 | 0.325 | 0.325 | 0.341 | 0.331 | 0.324 | 0.278 | 0.284 | 0.328 | 0.268 | 0.276 | 0.266 | 0.174 | 0.173 | 0.248 | 0.253 | 0.144 | 0.185 | 0.174 | 0.219 | 0.137 |
| Keyword | 57 | 0.330 | 0.315 | 0.224 | 0.225 | 0.288 | 0.284 | 0.216 | 0.259 | 0.290 | 0.250 | 0.241 | 0.360 | 0.380 | 0.251 | 0.253 | 0.249 | 0.312 | 0.286 | 0.260 | 0.241 | 0.309 | 0.209 | 0.205 | 0.090 | 0.098 | 0.260 | 0.108 | 0.121 | 0.079 | 0.116 |
| Non-Question | 46 | 0.450 | 0.448 | 0.428 | 0.433 | 0.436 | 0.437 | 0.427 | 0.440 | 0.384 | 0.371 | 0.395 | 0.393 | 0.421 | 0.381 | 0.307 | 0.354 | 0.370 | 0.265 | 0.345 | 0.337 | 0.308 | 0.294 | 0.254 | 0.125 | 0.127 | 0.237 | 0.135 | 0.117 | 0.109 | 0.143 |
| Opinion | 50 | 0.484 | 0.491 | 0.471 | 0.453 | 0.454 | 0.449 | 0.430 | 0.464 | 0.458 | 0.435 | 0.443 | 0.367 | 0.379 | 0.373 | 0.406 | 0.416 | 0.301 | 0.368 | 0.366 | 0.357 | 0.308 | 0.276 | 0.272 | 0.250 | 0.256 | 0.211 | 0.237 | 0.233 | 0.214 | 0.147 |
| Summarization | 90 | 0.381 | 0.374 | 0.359 | 0.353 | 0.370 | 0.374 | 0.352 | 0.383 | 0.362 | 0.350 | 0.337 | 0.367 | 0.370 | 0.341 | 0.327 | 0.340 | 0.309 | 0.304 | 0.325 | 0.314 | 0.275 | 0.223 | 0.200 | 0.203 | 0.203 | 0.154 | 0.178 | 0.226 | 0.200 | 0.184 |
| Troubleshooting | 12 | 0.544 | 0.560 | 0.548 | 0.548 | 0.654 | 0.654 | 0.465 | 0.449 | 0.477 | 0.410 | 0.358 | 0.607 | 0.552 | 0.570 | 0.429 | 0.381 | 0.518 | 0.405 | 0.471 | 0.443 | 0.467 | 0.472 | 0.486 | 0.314 | 0.314 | 0.482 | 0.269 | 0.258 | 0.230 | 0.310 |

### По `dependent` (эвристика RuleRouter: later-ход с местоимением, короткий или без вопроса; first_turn — первый ход)

| dependent | n | llm_rewrite:dense+rerank | llm_rewrite:hybrid+rerank | chiq:dense+rerank | chiq:hybrid+rerank | gold_rewrite:hybrid+rerank | gold_rewrite:dense+rerank | chiq:bm25+rerank | chiq:hybrid | llm_rewrite:bm25+rerank | chiq:dense | llm_rewrite:dense | last:hybrid+rerank | last:dense+rerank | gold_rewrite:bm25+rerank | gold_rewrite:dense | llm_rewrite:hybrid | last:bm25+rerank | last:dense | chiq:bm25 | gold_rewrite:hybrid | last:hybrid | llm_rewrite:bm25 | gold_rewrite:bm25 | user_concat:hybrid+rerank | user_concat:dense+rerank | last:bm25 | user_concat:dense | user_concat:hybrid | user_concat:bm25+rerank | user_concat:bm25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| False | 290 | 0.441 | 0.446 | 0.444 | 0.447 | 0.409 | 0.412 | 0.438 | 0.408 | 0.403 | 0.418 | 0.418 | 0.407 | 0.406 | 0.362 | 0.381 | 0.328 | 0.342 | 0.377 | 0.318 | 0.302 | 0.296 | 0.220 | 0.191 | 0.171 | 0.174 | 0.179 | 0.164 | 0.163 | 0.165 | 0.129 |
| True | 385 | 0.380 | 0.373 | 0.353 | 0.349 | 0.359 | 0.351 | 0.342 | 0.362 | 0.337 | 0.336 | 0.334 | 0.309 | 0.306 | 0.320 | 0.302 | 0.307 | 0.269 | 0.254 | 0.317 | 0.280 | 0.242 | 0.233 | 0.208 | 0.124 | 0.122 | 0.173 | 0.141 | 0.147 | 0.117 | 0.136 |
| first_turn | 102 | 0.620 | 0.623 | 0.620 | 0.623 | 0.623 | 0.620 | 0.562 | 0.473 | 0.562 | 0.499 | 0.499 | 0.623 | 0.620 | 0.562 | 0.499 | 0.473 | 0.562 | 0.499 | 0.335 | 0.473 | 0.473 | 0.335 | 0.335 | 0.623 | 0.620 | 0.335 | 0.499 | 0.473 | 0.562 | 0.335 |

## 4. Оракул

Unsolvable — доля запросов, где ни одна стратегия не дала ненулевой метрики.

| срез | n | unsolvable (deployable) | unsolvable (+gold) | oracle deployable | oracle +gold |
|---|---|---|---|---|---|
| domain=clapnq | 208 | 0.062 | 0.058 | 0.716 | 0.725 |
| domain=cloud | 188 | 0.080 | 0.064 | 0.660 | 0.672 |
| domain=fiqa | 180 | 0.100 | 0.089 | 0.597 | 0.611 |
| domain=govt | 201 | 0.100 | 0.080 | 0.715 | 0.730 |
| turn=1 | 102 | 0.059 | 0.059 | 0.707 | 0.707 |
| turn=2 | 106 | 0.019 | 0.009 | 0.760 | 0.767 |
| turn=3 | 103 | 0.107 | 0.078 | 0.671 | 0.686 |
| turn=4 | 99 | 0.071 | 0.061 | 0.684 | 0.708 |
| turn=5 | 96 | 0.073 | 0.062 | 0.665 | 0.675 |
| turn=6+ | 271 | 0.122 | 0.107 | 0.632 | 0.645 |

## 5. Когда human rewrite помогает BM25 (later turns с rewrite)

win/tie/loss — сравнение `gold_rewrite:bm25` с `last:bm25` по запросу.

| срез | n | Δ mean | win | tie | loss |
|---|---|---|---|---|---|
| multi_turn=Clarification | 101 | 0.075 | 23 | 70 | 8 |
| multi_turn=Follow-up | 574 | 0.016 | 100 | 394 | 80 |
| dependent=False | 290 | 0.012 | 44 | 208 | 38 |
| dependent=True | 385 | 0.035 | 79 | 256 | 50 |
| question_type=Comparative | 31 | 0.074 | 7 | 20 | 4 |
| question_type=Composite | 41 | -0.022 | 6 | 28 | 7 |
| question_type=Explanation | 119 | 0.024 | 23 | 79 | 17 |
| question_type=Factoid | 187 | 0.029 | 34 | 136 | 17 |
| question_type=How-To | 61 | 0.038 | 10 | 43 | 8 |
| question_type=Keyword | 55 | -0.057 | 7 | 36 | 12 |
| question_type=Non-Question | 46 | 0.017 | 5 | 36 | 5 |
| question_type=Opinion | 47 | 0.065 | 11 | 30 | 6 |
| question_type=Summarization | 79 | 0.052 | 17 | 52 | 10 |
| question_type=Troubleshooting | 9 | 0.004 | 3 | 4 | 2 |

### Выигрыш от rewrite в зависимости от дефицита контекста

| дефицит | n | last | gold | Δ mean | win | loss |
|---|---|---|---|---|---|---|
| 0 | 177 | 0.240 | 0.234 | -0.005 | 10 | 13 |
| (0, 1/3) | 100 | 0.235 | 0.229 | -0.006 | 18 | 20 |
| [1/3, 2/3) | 216 | 0.164 | 0.192 | 0.027 | 47 | 33 |
| [2/3, 1] | 182 | 0.094 | 0.163 | 0.069 | 48 | 22 |
