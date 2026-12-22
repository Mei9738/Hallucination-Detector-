# Experiments

## Ticket 7: Error analysis (gradient boosting, val, cutoff 0.5)

| # | kind | task | prob | what's wrong | why the model failed |
|---|------|------|------|--------------|----------------------|
| 1 | missed | Summary | 0.15 | "at a local church": flagged as new info, but the context names the church | Questionable label (implicit_true) |
| 2 | missed | Summary | 0.3 | "Both women were injured": flagged as new info, and it's pure hallucination that doesn't exist in the context | Invented claim made of words that are in the context |
| 3 | missed | QA | 0.38 | "This process helps maintain the body's": flagged as new info, it was not mentioned in the context even it's correct | Questionable label (implicit_true)|
| 4 | missed | Summary | 0.43 | "July 4th,": flagged as conflict info, dates are different | Number problems: diluted |
| 5 | missed | Data2txt | 0.49 | "8:00 AM to 2:00 PM from Tuesday to Sunday": flagged as conflicted info, they open from Wed to Sunday (8am to 2pm) | Number problems: different format |
| 6 | missed | QA | 0.4 | "F", "180°C" : flagged as new info, the context didn't specify which unit of mesure and the answer contained both of them | Questionable label (implicit_true) |
| 7 | missed | QA | 0.33 | "green pepper" : flagged as new info, the context didn't specify which color | Questionable label (implicit_true) |
| 8 | missed | Summary | 0.44 | "running at just six months old", "before turning two years old" : flagged as conflicted info, the context contains different ages | Number problems: written as words |
| 9 | missed | Summary | 0.3 | "64-year-old" : flagged as new info, the context never mentioned age of the victim | Number problems: diluted |
| 10 | missed | QA | 0.33 | "until the asparagus is tender" : flagged as new info, the context never how should the texture be | Invented claim made of words that are in the context |
| 11 | false alarm | Summary | 0.53 | 83, it's from "summary in 83 words", not a fact | Meta text + paraphrase |
| 12 | false alarm | Summary | 0.51 | 'the years' | paraphrase|
| 13 | false alarm | Summary | 0.51 | "Saudi Arabia's": was flagged because the one that ends with `'s` isn't the one figuring the context | Entity problems: different format.|
| 14 | false alarm | QA | 0.64 | repeats steps "based on ..." and "Therefore .." | Meta text |
| 15 | false alarm | Data2txt | 0.77 | 3 | Number problems: different forma |
| 16 | false alarm | QA | 0.52 | % and pourcentage | Entity problems: different format + meta text |
| 17 | false alarm | Summary | 0.53 | 97 words | meta text |
| 18 | false alarm | Data2txt | 0.71 | working hours are written differently but the are correct | Number problems: different format |
| 19 | false alarm | Data2txt | 0.75 | working hours are written differently but the are correct | Number problems: different format |
| 20 | false alarm | Data2txt | 0.54 | working hours are written differently but the are correct | Number problems: different format |

| Group | Count | Missed | False alarm |
|---|---|---|---|
| **Number problems** | **8** | 4 | 4 |
| ↳ different format | 5 | 1 | 4 |
| ↳ diluted | 2 | 2 | 0 |
| ↳ written as words | 1 | 1 | 0 |
| **Questionable label (implicit_true)** | **4** | 4 | 0 |
| **Meta text** | **4** | 0 | 4 |
| **Invented claim from context words** | **2** | 2 | 0 |
| **Paraphrase** | **2** | 0 | 2 |
| **Entity problems: different format** | **2** | 0 | 2 |
|  |  | 10 | 12 |

Rows with two reasons (11, 16) are counted in both groups, so the false-alarm column adds up to 12.

### Conclusions
1. Number problems were the biggest group (8 of 20), mostly in Data2txt, where hours are written like 15:0 while answers say "3:00 PM".
2. These could be fixed in the current features by converting values to one common format before comparing (times, number words like "six", %, 's).
3. Surface features can never catch an invented claim made of words that are already in the context (e.g. "Both women were injured"). This needs a model that understands meaning.
4. 4 of the 10 misses had questionable labels (true facts that weren't in the context), so the detector's real miss rate is probably lower than the metrics show.

## Ticket 8: Zero-shot NLI (`cross-encoder/nli-deberta-v3-base`, val row 0)

All numbers below come from one example (val row 0, true label 0 = supported), so they show how the method behaves, not how well it scores overall.

### Findings
1. With ~475-token premises the NLI model predicts neutral even for clearly supported sentences. With a single-sentence premise, the same pair scores 0.985 entailment.
2. To avoid the model saying neutral to supported answers we tried to split it into premise sentences but then we ended with answer needing context from more than 1 context sentence (answer sentence 3 scored 0.0003; its information was split across context sentences 3 and 4).
3. Windows of 2 sentences fixed answer sentences 1–3 (from ~0.001 to ~0.996), because each window is short enough for the model but still holds two neighbouring sentences.
4. Answer sentence 4 still fails (0.004 with window 2, 0.02 with window 3), and because we take the min, it makes the whole answer look hallucinated. Its facts come from context sentences 0, 20 and 22, which are too far apart for any small window. A bigger window wouldn't help: it would be a long premise again, and long premises make the model say neutral (finding 1). This is a limit of the method.

### Results on a 200-row val sample (window 2)
Random sample of 200 val rows (`random_state=42`): 78 Data2txt, 65 Summary, 57 QA.

- each example took around 40s on CPU(200 row random sample, window 2) which took around 2h. Then we did run ROC-AUC which was 0.593 because the method(model + window + min rule) was not able to separate hallucinated from supported answers so we tried to check them by task_type aka(QA 0.695, Summary 0.466, Data2txt 0.478) the conclusion is we ended in the flip coin situation when it comes to Summary and Data2txt.
- Also what made it challenging a bit is that Data2txt contexts are JSON so the sentence splitter and the model both struggle.
- So the detector flags ~92% of answers but only 49.5% are really hallucinated, that's why our min rule is probably too harsh so next thing we will be comparing mean vs min using saved sentence scores.

### Aggregation choice: min vs mean (same 200-row sample, window 2)
So we tried to check ROC-AUC with the min vs the mean rule and what we noticed is there is an improvement when it comes to Data2txt and Summary with the mean rule, because their answers have more sentences, so there are more chances for one sentence to get a wrong low score. When it comes to QA it's preferable to use the min rule because the answers are shorter (fewer sentences).

| task type | min rule | mean rule |
|---|---|---|
| Data2txt | 0.478 | 0.698 |
| QA | 0.695 | 0.625 |
| Summary | 0.466 | 0.614 |
| overall | 0.593 | 0.654 |

- DocMind only produces QA answers, so I'll go with the min rule there. But there were only 57 QA rows, so the gap (0.07) could be luck.
- When comparing with the other models (Ticket 10), I'll use the mean rule, because it's better on all three task types together.

## Ticket 9: Fine-tuning

### Long inputs: simple truncation as a baseline
After testing our data (context + answer, `microsoft/deberta-v3-small` tokenizer, train split) we found that more than half of it is more than 512 tokens (69%), so we checked each task type and we noticed that Data2txt and Summary exceed 512 tokens the most.

| task type | rows over 512 tokens |
|---|---|
| Data2txt | 99.9% |
| Summary | 76% |
| QA | 29% |
| overall | 69% |

- We decided to start with simple truncation as a baseline, by keeping the whole answer and cutting the end of the context. That way we can improve only where it clearly hurts. QA is the least affected, and it's the task type DocMind uses.
- We avoided windowed training because it might create even more noisy labels than truncation: RAGTruth labels the whole answer, so a window that doesn't contain the supporting fact would still get the label "supported".

### The bar to beat: gradient boosting on the full val set
Gradient boosting (Ticket 6) trained on train, ROC-AUC on the full val set (`notebooks/05_error_analysis.ipynb`):

| task type | gradient boosting (val) |
|---|---|
| Data2txt | 0.700 |
| QA | 0.778 |
| Summary | 0.684 |
| overall | 0.795 |

The model isn't lazy. It still scores well within each task type, so it's picking up real signs of hallucination. But some hints, like answer length or lots of numbers, can tell it an answer is probably Data2txt without it checking any facts. So the overall score partly gives it credit for knowing which task has more hallucinations. The per-task score only gives credit for telling bad answers from good ones within the same task.

- Bar for DocMind: 0.778 because QA is what DocMind uses.

### Dropped row and training settings
While we were trying to tokenize the context + output, the truncation failed because one of the outputs is quite large (exceeds 509 tokens), so we decided to drop 1 train row since it didn't affect our val, rather than trying to truncate the longest ones, which might impact the answers. The row was odd anyway: its "summary" was almost a full copy of the article.

We then created a `compute_metrics` function to compute ROC-AUC on val after each epoch, and passed it to the `Trainer`. The settings:

- **Learning rate 2e-5:** we went with a small learning rate because the model already knows language, and big nudges could damage what it knows (catastrophic forgetting). It learns more slowly, but it's safer.
- **3 epochs:** 2 won't show much, so we added a third. It's safe because we keep the epoch with the best ROC-AUC on val.
- **Batch size 16:** a common starting point. It fits on the T4 GPU: training ran without running out of memory.

### Results: DeBERTa epoch 2 on the full val set
Fine-tuning on a Colab T4 GPU (`notebooks/07_finetune_colab.ipynb`). Training log:

| epoch | train loss | val loss | ROC-AUC (val) |
|---|---|---|---|
| 1 | 0.566 | 0.506 | 0.827 |
| 2 | 0.491 | 0.497 | 0.8349 |
| 3 | 0.429 | 0.516 | 0.8355 |

We chose to run 3 epochs, and at epoch 3 the train loss went down while the val loss went up, so the model started memorizing (overfitting). So we went with epoch 2, even though its ROC-AUC was slightly lower (the gap is tiny, practically a tie).

| task type | gradient boosting (val) | DeBERTa epoch 2 (val) |
|---|---|---|
| Data2txt | 0.700 | 0.874 |
| QA | 0.778 | 0.814 |
| Summary | 0.684 | 0.636 |
| overall | 0.795 | 0.835 |

Then we did the per-task results vs gradient boosting: QA beats the DocMind bar, and Data2txt improved, meanwhile Summary got lower because the end of the article gets cut, so when a summary uses something from that part, the model can't see the evidence and the claim looks unsupported.
