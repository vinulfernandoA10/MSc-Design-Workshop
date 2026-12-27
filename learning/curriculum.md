# Curriculum map: "Honest confidence", a course on this thesis

> Drafted by Claude (AI) from this repository's results and code, as a study aid.
> Per the programme's academic-integrity policy, don't copy it into the thesis as your own writing.

**How it works.** Each level is 3–6 short lessons. A lesson is one paragraph, then 3 quick questions
(multiple choice, true/false, "which example fits", "spot the mistake"), each with an explanation.
A level ends with a mixed review quiz and a "say it in your own words" answer that Claude gives feedback on.
Scoring **80% or more** on the review and writing the own-words answer unlocks the next level.
Progress is saved to your Claude account (or, if that isn't available, to your browser).
The interactive page is `learning/course.html`.

| Level | Title | What it teaches | Your results used as examples |
|---|---|---|---|
| 1 | Foundations | Machine learning as learning from examples; data, labels, classes; training / validation / test sets as practice papers, mock exam and final exam; overfitting | The four MedMNIST datasets; PneumoniaMNIST seed 0: epoch 5 vs epoch 100 (accuracy 0.894 → 0.843, NLL 0.437 → 1.387) |
| 2 | How an image classifier works | Layered pattern-finders and weights; convolutional networks and ResNet-18 (and the small-image first layer); why 28×28; logits, softmax, probabilities, confidence | 80 training runs × 26 test sets; interactive softmax slider |
| 3 | How a model learns | Loss as a "how wrong was I" score; cross-entropy and why it drifts to overconfidence; NLL; optimiser (Adam), learning rate, batches, epochs; random seeds and 5 repeats | Recipe: lr 0.001, batch 128, 50 epochs, step-downs at 25 and 37; "0.838 ± 0.006" |
| 4 | Judging a model | Accuracy; imbalance; balanced accuracy and recall; majority-class collapse; AUC as ranking; NLL as right-and-honest | DermaMNIST accuracy 0.736 vs balanced 0.444; accuracy 0.573 → 0.596 while balanced accuracy 0.340 → 0.319; label smoothing AUC 0.945 → 0.840 |
| 5 | Confidence and calibration | What "90% sure" should mean; over- and underconfidence; reliability diagrams; ECE (15 bins); why doctors need honest confidence | ECE toy check (0.4); PneumoniaMNIST CE ECE 0.122; why figure 3 reads lower than the tables |
| 6 | Fixing calibration | Temperature scaling; label smoothing; focal loss (γ = 3); MC Dropout (20 passes); deep ensembles; the cost of each | BloodMNIST T ≈ 1.95, ECE 0.029 → 0.010; severity-5 ECE: LS 0.194, focal 0.212, CE ensemble 0.216, CE 0.289 |
| 7 | Distribution shift | What shift is; the 5 corruptions × 5 severities; label shift (class-mix mismatch); why temperature scaling can't fix label shift and can make robust methods fragile | BloodMNIST CE ECE 0.029 → 0.413; PneumoniaMNIST 74.2% vs 62.5%; gap +0.104 → +0.104; LS + TS worse in 20/20 pairs; interactive ECE-vs-severity chart |
| 8 | Selective prediction | Saying "I don't know"; coverage and risk; risk–coverage curves; AURC and E-AURC; calibration vs ranking as different skills | Accuracy 0.838 → 0.901 on the 80% most confident; Spearman ρ −0.23 to +0.40; LS E-AURC 0.161 vs CE 0.043 |
| 9 | Out-of-distribution detection | Foreign vs shifted images; max-softmax as an alarm; OOD AUROC; why confidence measures boundaries, not familiarity | BloodMNIST 0.30 (0.18 vs X-rays), OrganCMNIST 0.90; no method significant; ensembles slightly better |
| 10 | Doing science properly | Fair comparisons; pairing by seed; Wilcoxon signed-rank; p-values (what they are and aren't); multiple comparisons and Holm; checkpoint selection (val AUC vs val NLL); limitations | 20 pairs; n = 5 can't reach p < 0.0625; Holm 0.01/0.04/0.03 → 0.03/0.06/0.06; ECE spread ± 0.024 → ± 0.009 |
| 11 | Your thesis, put together | RQ1 (calibration under shift), RQ2 (temperature scaling and label shift), RQ3 (calibration vs selective prediction), RQ4 (cheap methods vs ensembles), the OOD check, the take-home message | All headline findings from README.md |
| ★ | Thesis boss level | 10 examiner-style questions (80% to pass) and 4 spoken-style viva answers with feedback and a model answer | Defending choices: NLL selection, pooling, synthetic corruptions, recommending label smoothing, next steps |

**Note on wording.** The research-question wording in Level 11 is a plain summary taken from README.md;
use the exact wording from your thesis in the viva.

**Illustrations vs results.** The softmax, temperature and reliability-diagram widgets use made-up
numbers and say so; every other number in the course comes from the `results_*`, `significance_*`,
`rq3_rq4_summary.md` and `results_ood.md` files, or from the code (`train_baseline.py`, `corrupt.py`,
`temp_scale.py`, `significance.py`).
