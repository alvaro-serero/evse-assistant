# Evaluation summary

Local model: `microsoft/Phi-3.5-mini-instruct (3.82B)`. API model: `claude-opus-5-5`. Questions: 50 (TriviaQA rc.nocontext validation, fixed random subset).

## Detecting wrong answers (M = 5)

| Score | AUROC | 95% bootstrap CI |
| --- | --- | --- |
| EVSE | 0.893 | [0.79, 0.97] |
| SE | 0.786 | [0.64, 0.91] |

Local accuracy (string match): 56%. Mean EVSE: 0.89 bits on correct answers, 2.12 on wrong ones. Mean unobserved mass m(Theta): 0.47.

## Escalation threshold

Chosen threshold: **EVSE > 2.304 bits** (Youden's J = TPR - FPR maximised on the ROC of EVSE (M=5); J = 0.65).

## Accuracy / cost trade-off

| System | Accuracy | API calls | API cost (USD) |
| --- | --- | --- | --- |
| Local only | 56% | 0 | 0 |
| Hybrid, EVSE gate (chosen threshold) | 82% | 16 | 0.0264 |
| Hybrid, SE gate (its own Youden threshold) | 88% | 27 | 0.0345 |
| Random gate, same number of calls | 68% | 16 | |
| API only | 94% | 50 | 0.0507 |

With the chosen threshold the API fixes 13 wrong local answers and breaks 0 correct ones, and 34 of 50 API calls are saved. Leave-one-out estimate of the hybrid accuracy: 82%. Area under the accuracy-vs-calls curve: EVSE 0.835, SE 0.805.

## Influence of the number of samples M

| M | AUROC EVSE | AUROC SE | Local accuracy |
| --- | --- | --- | --- |
| 3 | 0.862 | 0.661 | 56% |
| 5 | 0.893 | 0.786 | 56% |
| 10 | 0.919 | 0.858 | 54% |

## Claude as a judge vs string matching

Local accuracy: 56% by string matching, 54% by the judge. Agreement 98%, Cohen's kappa 0.96. AUROC with judge labels: EVSE 0.894, SE 0.770.

| Question | Local answer | Reference | String match | Judge |
| --- | --- | --- | --- | --- |
| Ecuador has a border with Peru and which other country ? | Colombia and Brazil | Colombia | True | False |

## Latency

Local sampling (10 answers): 1.92 s per question. NLI + scoring: 0.00 s. Claude API: 1.17 s per call.

## Demo examples

* Confident: "Which US artist married Lee Krasner in 1945?" -> Jackson Pollock (EVSE 0.03)
* Escalated: "Theon Greyjoy, a character in the television series ‘Game of Thrones’, is played by the younger brother of which English singer?" -> local Peter Dinklage, younger brother of Davy Jones, an English singer with the band The Waterboys., API Lily Allen, reference Lily Allen (EVSE 2.58)
