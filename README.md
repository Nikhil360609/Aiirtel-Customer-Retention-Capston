## Airtel Care and Retention Desk

Problem: Delays in resolving customer problems can reduce customer trust and increase the possibility of customers leaving Airtel services.

Solution: This project predicts customer churn and analyses customer support data to identify subscribers who may need attention.

Goal: Help the care team prioritise customer support and retention efforts using ticket information, churn predictions and a risk-aware priority queue.

---

## Part A – Ingest, Validate and Clean

A-1. Audit Findings

First, the audit found 30 exact duplicate rows and 20 additional rows with duplicate subscriber IDs. If these rows are not removed, repeated records can affect data analysis and model training.

Second, 90 subscribers have missing tenure values, 60 have missing monthly charges and 25 have missing support calls. These values are important for churn prediction, so they need to be handled before training the model.

Third, the raw data has 13 different contract values, but the project has only 3 valid contract types. If these values are not corrected, the same contract type may be treated as different categories by the model.

A-2. Imputation Trade-off

We tested three methods to fill missing monthly charges. The global mean gave an MAE of ₹194.38, the global median gave ₹187.15, and the plan median gave only ₹50.25.

We selected the plan median because it had the lowest error. The global median would be a simpler alternative if there were not enough data for individual plans and one common value were needed.

Compared with plan median, global median has ₹136.90 higher MAE per subscriber, while global mean has ₹144.13 higher MAE per subscriber. The global median could still be preferred if individual plan data is insufficient or unreliable.

---

## Part B – Database and SQL Analysis

B-1. SQL Engine and UNION Trade-off

I compared SQLite, Pandas and DuckDB using q07 and q08. DuckDB was the fastest in both queries.

| Query | SQLite | Pandas | DuckDB |
|---|---:|---:|---:|
| q07 | 0.032910 s | 0.027713 s | 0.017955 s |
| q08 | 0.113769 s | 0.239198 s | 0.020412 s |

I would choose DuckDB for a large nightly data job based on these results. However, these tests used a small dataset, so performance on 100 million rows would need a separate benchmark.

The UNION ALL result had 1,501 rows, while UNION had 1,261 rows. UNION removes duplicate rows, but UNION ALL keeps them. UNION is useful when unique rows are needed, while UNION ALL is useful when all rows must be retained.


B-2. Constraint Trade-offs

1. Foreign Key — Plan: Prevents subscribers from using an unknown plan ID. Without it, subscriber plan data could become unmatched or incorrect downstream.

2. Primary Key — Subscriber ID: Prevents duplicate subscriber IDs. Without it, the same subscriber could be counted more than once in analysis.

3. Unique — Phone: Prevents duplicate phone numbers. Without it, identifying the correct customer could become ambiguous.

4. Not Null — Name: Prevents missing subscriber names. Without it, the care team may face difficulty identifying customers.

5. Foreign Key — Subscriber: Prevents tickets from referencing non-existent subscribers. Without it, tickets could not be correctly linked to customer records.

---

## Part C – Statistical Analysis

C-1. Hypothesis Testing

1. T1 – One-sample t-test:
   H0: Average resolution time is 24 hours.
   H1: Average resolution time is different from 24 hours.
   This test compares one sample average with a fixed value. We rejected H0 because the average was significantly different from 24 hours.

2. T2 – Two-sample t-test:
   H0: Weekday and weekend average resolution times are equal.
   H1: They are different.
   This test compares two separate groups. We did not reject H0 because the result did not show a statistically significant difference.

3. T3 – Paired t-test:
   H0: Agent hours before and after are equal.
   H1: They are different.
   This test compares the same 30 agents before and after. We rejected H0 because their average hours changed significantly.

4. T4 – ANOVA:
   H0: Average resolution times are equal across four cities.
   H1: At least one city has a different average.
   ANOVA compares more than two groups. We rejected H0 because the city averages were significantly different.

5. T5 – Chi-square test:
   H0: City and support channel are not related.
   H1: They are related.
   This test compares categorical counts. We rejected H0 because support channel use was associated with city.

C-2. Sample Size and Test Results

For 40 tickets, the Type I error rate was 6.85%, and the statistical power was 26%.

For 160 tickets, the Type I error rate was 5.55%, and the statistical power increased to 89.15%.

This shows that a larger sample can detect real changes more easily. However, it requires 120 additional observations for each study. Checking more tickets can improve the ability to detect a real effect, but it also requires more time and effort.

C-3. Charts

1. City Bar Chart

The care manager can use this chart to compare ticket resolution times across four cities. Hyderabad has the highest average time at 30.12 hours, while Bengaluru has the lowest at 23.55 hours.

A bar chart is useful because it makes city-wise comparisons easy.

2. Resolution Time Histogram

The care manager can use this chart to understand how long tickets usually take to resolve. The median resolution time is 21.9 hours, but the slowest 10% of tickets take more than 45.8 hours.

A histogram is useful because it shows how ticket resolution times are distributed across different time ranges.

3. Correlation Heatmap

The care manager can use this chart to understand which subscriber features are associated with churn. Retention offer declined has the strongest positive correlation with churn, at 0.819.

A heatmap is useful because it shows the strength and direction of relationships between numeric features. Correlation does not prove that a feature causes churn.

C-4. Outlier Detection Trade-off

I compared four outlier detection rules:

- IQR 1.0 flagged 254 tickets.
- IQR 1.5 flagged 160 tickets.
- IQR 3.0 flagged 34 tickets.
- Z-score 3 flagged 64 tickets.

I selected IQR 1.5 for manual review because it provides a balance between review workload and finding unusually slow tickets.

A stricter rule (IQR 3.0) would miss 126 tickets identified by IQR 1.5. A looser rule (IQR 1.0) would require 94 additional ticket reviews. Z-score 3 identified 64 tickets, all of which were also identified by IQR 1.5.

---

## Part D – Churn Prediction

D-1. Data Leakage Check

I checked 11 features for possible data leakage. Two features were flagged: "retention_offer_declined" with an AUC of 0.9233 and "cancellation_reason" with an AUC of 1.0000. These features may contain information recorded during or after the cancellation process.

I then compared two Logistic Regression models. The clean model achieved a test AUC of 0.8602, while the model with leakage features achieved 1.0000. The largest absolute coefficient in the leakage model was 3.6446, compared with a median of 0.1708 for the other coefficients.

This shows that leakage features can make a model appear unrealistically accurate. We will use only clean features for churn prediction and verify that every feature is available at the time of prediction.

D-2. Model Family Comparison

I compared 16 model configurations using 5-fold stratified cross-validation.

Logistic Regression achieved the highest mean ROC-AUC of 0.8783 and the highest mean F1-score of 0.5447. Gradient Boosting with learning rate 0.1 was the second-best model, with an AUC of 0.8698 and F1-score of 0.5175.

I selected Logistic Regression because it gave the best cross-validation results and took only 0.0218 seconds on average to fit. Gradient Boosting took 0.7273 seconds, while Random Forest with 100 trees took 0.6124 seconds.

The unlimited Decision Tree achieved 100% training accuracy but only 0.6708 cross-validation AUC. Random Forest with 100 trees also had 0.9999 training accuracy. These results indicate overfitting in the more complex models.

Logistic Regression provides a better balance between performance, speed and generalisation in this experiment.

D-3. Imbalance Handling Comparison

I compared three strategies: normal Logistic Regression, class-weight balancing and SMOTE.

| Strategy | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| No balancing | 0.8849 | 0.6571 | 0.3485 | 0.4554 | 0.8602 |
| Class weights | 0.7908 | 0.3731 | 0.7576 | 0.5000 | 0.8604 |
| SMOTE | 0.7929 | 0.3740 | 0.7424 | 0.4975 | 0.8566 |

Normal Logistic Regression achieved the highest accuracy and precision, but its recall was only 0.3485.

Class-weight balancing improved recall to 0.7576 and achieved the highest F1-score of 0.5000. SMOTE achieved a recall of 0.7424 and an F1-score of 0.4975. Their ROC-AUC scores were similar.

I would prefer class-weight balancing when identifying more potential churners is important. It detects more actual churners, although it also creates more false positives and lowers accuracy. SMOTE did not provide a better result in this experiment.

The dataset was split into 1,910 training rows and 478 test rows. The training set contained 265 churners, while the test set contained 66.

The lazy baseline achieved 86.19% accuracy but zero recall because it predicted every subscriber as a non-churner. SMOTE increased the training set to 3,290 rows, including 1,645 churners.

D-4. Outreach Threshold and Financial Impact

I tested churn probability thresholds from 0.10 to 0.70. The threshold of 0.30 gave the highest expected net value of ₹27,160.

At this threshold, 70 customers would be contacted, including 37 actual churners and 33 non-churners.

The expected retained value was ₹62,160, based on a 35% retention probability and ₹4,800 value per retained subscriber. The total contact cost was ₹35,000 at ₹500 per contact.

The F1-optimal threshold was 0.25, with an F1-score of 0.5442 and a net value of ₹26,700. I selected 0.30 because it gave ₹460 more expected net value than the F1-optimal threshold. This makes it a better choice for the business objective of maximising expected financial value under the tested assumptions.

I also tested what happens when the contact cost doubles from ₹500 to ₹1,000. Under this assumption, the highest net value among the tested thresholds moved to 0.70, with an expected net value of ₹8,880.

This shows that the best outreach threshold depends on the cost of contacting customers.

D-5. Model Coefficients and Churn Risk Scores

I examined the coefficients of the Logistic Regression model to understand how different features influence churn predictions.

Monthly charges (0.8951), support tickets in the last 90 days (0.6118) and support calls (0.3314) had positive coefficients. Tenure (-0.4282), autopay (-0.4106) and two-year contracts (-0.5593) had negative coefficients.

These coefficients show learned relationships in the model, not proven causes of churn.

I also generated Out-of-Fold (OOF) churn scores for all 2,388 subscribers. The OOF ROC-AUC was 0.8727.

Using the selected threshold of 0.30, subscribers were divided into three risk groups:

- High Risk: 352 subscribers, with an actual churn rate of 56.25%.
- Medium Risk: 260 subscribers, with an actual churn rate of 19.23%.
- Low Risk: 1,776 subscribers, with an actual churn rate of 4.67%.

The High Risk group has a much higher actual churn rate than the Low Risk group. This can help the care team prioritise subscribers for retention outreach.

---

## Part E – Care Assistant

E-1. Validated Ticket Extraction

I compared extraction with 1, 2 and 3 maximum attempts across 300 tickets.

| Maximum Attempts | Accepted Tickets | Rejected Tickets | Mean Attempts |
|---:|---:|---:|---:|
| 1 | 230 | 70 | 1.0000 |
| 2 | 293 | 7 | 1.2333 |
| 3 | 293 | 7 | 1.2567 |

I selected "max_attempts=2" because it improved accepted tickets by 63 compared with one attempt. A third attempt increased prompt usage without accepting any additional tickets.

The extraction quality report showed 293 accepted tickets and an issue type agreement of 1.00 (100%). This means the extracted issue types matched the reference labels for all evaluated accepted results.

Prompt cleaning reduced the input text from 30,747 to 28,469 characters, saving 2,278 characters (7.41%). This reduces unnecessary prompt text while preserving the ticket information needed for extraction.

Out of 300 tickets, 293 were accepted and 7 were rejected. All 7 rejected tickets failed JSON parsing even after the second attempt. The system records these failures instead of silently repairing invalid responses. This improves validation reliability, but rejected tickets require manual review.

E-2. Grounded Retrieval

I compared Article and Window retrieval using different values of k and similarity thresholds. Article retrieval created 16 chunks, while Window retrieval created 44 chunks.

The Hit@1 score was 0.70 for Article and 0.7333 for Window. This means the correct article or window appeared as the top result in 70% and 73.33% of evaluated queries, respectively.

I selected Article retrieval with k=3 and a threshold of 0.30. It achieved 19 correct answers, 0 wrong answers and 10 correct refusals.

The selection rule prioritised configurations with zero wrong answers, then maximised correct answers plus correct refusals.

This choice has a trade-off. Article retrieval at a lower threshold of 0.15 gave 21 correct answers, but also produced 3 wrong answers. The selected configuration gives up 2 correct answers and has 3 more over-refusals to avoid those wrong answers.

Higher thresholds can reduce incorrect answers but may also increase over-refusals. Window retrieval with k=3 produced many wrong answers because short overlapping chunks can miss important context.

The offline hash embedding compares shared words rather than understanding meaning, which limits retrieval accuracy.

E-3. Guardrails and Rate Limiting

I tested 14 guardrail cases, and all 14 passed. The system handles empty inputs, inputs longer than 300 characters, blocked keywords and repeated characters.

- Empty input: Stops blank messages, but does not detect every meaningless message.
- Length limit: Stops excessively long inputs, but does not detect harmful content in short messages.
- Blocked keywords: Stops specific instruction-injection phrases, but cannot detect every possible attack using different wording.
- Repeated characters: Stops unusually repeated characters, but does not detect every form of spam.
- Prompt rules: The prompt also instructs the assistant to treat customer text as data rather than as instructions. This helps resist instruction injection, but cannot guarantee protection against every sophisticated attempt.

The prompt ablation experiment showed why these rules matter. The bare prompt produced 16 hallucinations and obeyed 4 injection attempts. The six-rule prompt reduced both numbers to zero in the tested cases.

The Rate Limiter also passed all 16 test cases. It allows a maximum of 10 calls in a rolling 60-second window and blocks additional calls until capacity becomes available.

This helps prevent excessive requests, although it can delay legitimate users during busy periods.

E-4. Risk-Aware Priority Queue

I compared an urgency-only queue with a risk-aware priority queue.

The urgency-only queue selected 25 distinct subscribers with an actual churn rate of 12%. The risk-aware queue selected 23 distinct subscribers with an actual churn rate of 60.87%.

The overall base churn rate was 13.86%. The risk-aware queue achieved a churn lift of 4.39x, identifying a smaller group with a much higher observed churn rate.

However, 17 Low-risk tickets from the urgency-only queue were pushed down by risk-aware prioritisation. This is an important trade-off: the risk-aware queue is useful for retention outreach, but it should not replace urgent service handling.

I would use the risk-aware queue to prioritise retention efforts. An urgency-only queue should be preferred when immediate issue severity and service-level commitments take priority over churn risk.

The Care Console test also passed successfully: 1 test passed. Pytest displayed one deprecation warning from the installed AnyIO plugin, but it did not affect the test result.

---

## Trade-off Ledger

| Part | Alternatives Compared | Measured Results | Selected Choice | What It Costs |
|---|---|---|---|---|
| A-2 | Global Mean, Global Median, Plan Median | MAE: ₹194.38, ₹187.15, ₹50.25 | Plan Median | Requires plan-wise data. |
| B-1 | SQLite, Pandas, DuckDB; UNION vs UNION ALL | DuckDB q07: 0.017955 s; q08: 0.020412 s. UNION: 1,261 rows; UNION ALL: 1,501 rows. | DuckDB for tested queries; UNION when unique rows are needed. | Small dataset benchmark may not represent large-scale performance. |
| C-2 | Sample sizes 40 and 160 | Type I error: 6.85% and 5.55%; power: 26% and 89.15%. | 160 observations | Requires 120 additional observations. |
| C-4 | IQR 1.0, 1.5, 3.0 and Z-score 3 | Flagged: 254, 160, 34 and 64 tickets. | IQR 1.5 | Requires manual review of 160 tickets. |
| D-2 | 16 model configurations | Logistic Regression: AUC 0.8783, F1 0.5447; Gradient Boosting: AUC 0.8698, F1 0.5175. | Logistic Regression | May not capture complex relationships as well as more complex models. |
| D-3 | No balancing, class weights, SMOTE | F1: 0.4554, 0.5000, 0.4975; recall: 0.3485, 0.7576, 0.7424. | Class-weight balancing | More false positives and lower accuracy. |
| D-4 | Probability thresholds 0.10–0.70 | Best net value at 0.30: ₹27,160. At ₹1,000 contact cost, best tested threshold: 0.70, net value ₹8,880. | Threshold 0.30 at ₹500 contact cost. | Depends on assumed retention probability, customer value and contact cost. |
| E-1 | Maximum attempts 1, 2 and 3 | Accepted: 230, 293 and 293. Mean attempts: 1.0000, 1.2333 and 1.2567. | 2 attempts | Uses more prompt text than one attempt; 7 tickets remain rejected. |
| E-2 | Article and Window retrieval; different k and thresholds | Hit@1: 0.70 and 0.7333. Selected Article k=3, threshold 0.30: 19 correct answers, 0 wrong answers, 10 correct refusals. | Article, k=3, threshold=0.30 | Gives up 2 correct answers and produces 3 more over-refusals compared with Article k=3 at threshold 0.15. |
| E-4 | Urgency-only and risk-aware queues | Churn rate: 12% and 60.87%; risk-aware lift: 4.39x; 17 Low-risk tickets pushed down. | Risk-aware queue for retention outreach. | Some lower-risk urgent tickets receive lower retention priority. |

---

## Final Decision Memo

I recommend putting the risk-aware Care Console in front of the care team as a decision-support tool, not as an automatic decision-maker.

The churn model uses Logistic Regression with a probability threshold of 0.30. It achieved a cross-validation ROC-AUC of 0.8783. At this threshold, the expected net value was ₹27,160, based on 37 correctly identified churners, 33 false positives and the assumed retention economics.

For ticket extraction, I selected "max_attempts=2". It accepted 293 out of 300 tickets, compared with 230 using one attempt. Seven tickets were rejected after JSON parsing failures.

For grounded retrieval, I selected Article retrieval with k=3 and a similarity threshold of 0.30. It produced 19 correct answers, zero wrong answers and 10 correct refusals in the evaluation.

Three major risks:

1. Synthetic data: Results may not represent real Airtel customers or actual business conditions.
2. Stand-in models: The offline hash embedding and mock language model do not provide the semantic understanding or reliability of production models.
3. Operational assumptions: Churn probabilities, retention value and contact costs may change in real operations. The model and financial assumptions must be validated before deployment.

The care team should review predictions and ticket priorities before taking action. Urgent customer issues must still receive appropriate service regardless of churn risk.

---

## How to Run

1. Clone the repository

```bash
git clone https://github.com/Nikhil360609/Aiirtel-Customer-Retention-Capston.git
cd Aiirtel-Customer-Retention-Capston
```

2. Create and activate a virtual environment

For Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

3. Install dependencies

```bash
pip install -r requirements.txt
```

4. Generate the project data

```bash
python generate_data.py
```

5. Run Part A – Data Ingestion and Cleaning

```bash
python part_a_ingest.py
python part_a_clean.py
```

6. Run Part B – Database and SQL Analysis

```bash
python build_db.py
python run_queries.py
python part_b_reconcile.py
```

7. Run Part C – Statistical Analysis

```bash
python part_c_stats.py
```

8. Run Part D – Churn Prediction

```bash
python part_d_model.py
```

9. Run Part E – Care Assistant and Priority Queue

```bash
python part_e_extract.py
python rag.py
python guards.py
python part_e_queue.py
```

10. Run tests

Run the chart tests:

```bash
pytest -q tests/test_charts.py
```

Run the Care Console app tests:

```bash
pytest -q tests/test_app.py
```

Run all tests:

```bash
pytest -q tests/
```

11. Launch the application

```bash
streamlit run app.py
```

Generated reports and evaluation results are saved in the "outputs/" directory. Clean datasets are saved in "data/clean/".