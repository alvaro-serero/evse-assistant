# Evaluation summary

Local model: `Qwen/Qwen2.5-3B-Instruct (3.09B)`. API model: `claude-opus-5-5`. Questions: 50 (TriviaQA rc.nocontext validation, fixed random subset).

## Detecting wrong answers (M = 5)

| Score | AUROC | 95% bootstrap CI |
| --- | --- | --- |
| EVSE | 0.846 | [0.73, 0.95] |
| SE | 0.752 | [0.60, 0.88] |

Local accuracy (string match): 52%. Mean EVSE: 1.48 bits on correct answers, 2.33 on wrong ones. Mean unobserved mass m(Theta): 0.75.

## Escalation threshold

Chosen threshold: **EVSE > 2.269 bits** (Youden's J = TPR - FPR maximised on the ROC of EVSE (M=5); J = 0.56).

## Accuracy / cost trade-off

| System | Accuracy | API calls | API cost (USD) |
| --- | --- | --- | --- |
| Local only | 52% | 0 | 0 |
| Hybrid, EVSE gate (chosen threshold) | 86% | 25 | 0.0304 |
| Hybrid, SE gate (its own Youden threshold) | 82% | 22 | 0.0309 |
| Random gate, same number of calls | 73% | 25 | |
| API only | 94% | 50 | 0.0507 |

With the chosen threshold the API fixes 17 wrong local answers and breaks 0 correct ones, and 25 of 50 API calls are saved. Leave-one-out estimate of the hybrid accuracy: 76%. Area under the accuracy-vs-calls curve: EVSE 0.808, SE 0.805.

## Influence of the number of samples M

| M | AUROC EVSE | AUROC SE | Local accuracy |
| --- | --- | --- | --- |
| 3 | 0.851 | 0.759 | 50% |
| 5 | 0.846 | 0.752 | 52% |
| 10 | 0.924 | 0.862 | 56% |

## Claude as a judge vs string matching

Local accuracy: 52% by string matching, 50% by the judge. Agreement 94%, Cohen's kappa 0.88. AUROC with judge labels: EVSE 0.882, SE 0.779.

| Question | Local answer | Reference | String match | Judge |
| --- | --- | --- | --- | --- |
| Who did Germany defeat to win the 1990 FIFA World Cup? | Germany defeated Argentina to win the 1990 FIFA World Cup. | Argentina | True | False |
| Which English football club play their home games at Craven Cottage? | Fulham play their home games at Craven Cottage. | Fulham FC | False | True |
| Late British singer-songwriter John Simon Ritchie was better known by what name? | John Simon Ritchie was better known by the name Johnny Cash. | Sid Vicious | True | False |

## Latency

Local sampling (10 answers): 2.88 s per question. NLI + scoring: 0.00 s. Claude API: 1.17 s per call.

## Demo examples

* Confident: "The Suez Canal joins the Red Sea and which other body of water?" -> The Suez Canal joins the Red Sea and the Mediterranean Sea. (EVSE 0.16)
* Escalated: "What were Benjy and Laska, which were sent into space in 1958?" -> local Benjy and Laska were cats sent into space as experimental animals by the United States as part of Project Pepe in 1958., API Mice, reference Mice (EVSE 2.58)
