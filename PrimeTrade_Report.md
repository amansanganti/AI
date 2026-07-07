# PrimeTrade.ai Assignment Report

## Executive Summary

This project analyzes **211,224 Hyperliquid trades** between **2023-05-01** and **2025-05-01**, merged with the Bitcoin Fear & Greed Index to test whether broader crypto sentiment influences trading outcomes. The combined dataset covers **32 traders** and **246 traded coins**.

The analysis shows that sentiment does matter, but not in a simplistic way. **Extreme Greed** produced the strongest average trade PnL at **67.89**, while **SELL** trades materially outperformed **BUY** trades in both win rate and average PnL. The trader population is highly skewed: a small group of accounts and coins drives a disproportionate share of net profitability.

The strongest business takeaway is that strategy quality appears more important than simply trading during fear or greed. Statistical tests show meaningful distributional and win-rate differences by sentiment, but the mean-PnL difference between fear and greed regimes is not statistically significant in a Welch t-test. This suggests that the edge likely comes from **how** traders behave inside each regime rather than from the regime label alone.

## Project Objective

The goal was to evaluate the relationship between Bitcoin market sentiment and trader performance, identify behavioral patterns, and translate the findings into actionable trading recommendations.

## Dataset Description

- **Fear & Greed Index**: Daily Bitcoin sentiment label and numeric score.
- **Hyperliquid Historical Trader Data**: Trade-level records containing account, coin, price, side, size, timestamps, fees, and realized PnL.

## Methodology

1. Loaded both datasets and standardized all column names.
2. Cleaned missing values, duplicates, and date/time formats.
3. Merged daily sentiment onto each trade using the trade date.
4. Engineered business features such as trade hour, weekday, profit flags, trade size categories, and profit percentage.
5. Performed exploratory analysis, statistical testing, and bonus machine learning.
6. Summarized findings into trader-facing recommendations.

## Data Cleaning

- Removed duplicate rows from both datasets.
- Parsed `date`, `timestamp_ist`, and Unix timestamp fields into proper datetime columns.
- Converted numeric trade fields such as `closed_pnl`, `size_usd`, and `execution_price` into numeric types.
- Dropped trades without valid timestamps or essential financial fields.
- Preserved six unmatched trades as `Unknown` sentiment because the sentiment dataset ends one day after the trading sample and should not be forward-filled blindly.

## Core KPIs

| metric                 |            value |
|:-----------------------|-----------------:|
| Number of trades       | 211224           |
| Unique traders         |     32           |
| Unique coins           |    246           |
| Average PnL            |     48.749       |
| Median PnL             |      0           |
| Total Profit           |      1.32457e+07 |
| Total Loss             |     -2.94879e+06 |
| Net PnL                |      1.0297e+07  |
| Win Rate               |      0.411265    |
| Loss Rate              |      0.0830351   |
| Break-even Rate        |      0.5057      |
| Average Trade Size USD |   5639.45        |
| Profit Factor          |      4.49193     |
| Sharpe-like Ratio      |      0.0530362   |

## EDA and Visual Insights

### 1. Sentiment Distribution

![Sentiment Distribution](outputs/plots/sentiment_distribution.png)

Insight: Trade flow is concentrated in regular **Fear** and **Greed** regimes rather than the extremes. That matters because headline narratives often emphasize extreme conditions, but the dataset shows that most operational decisions are made in more normal sentiment environments.

### 2. Average PnL by Sentiment

![Average PnL by Sentiment](outputs/plots/avg_pnl_by_sentiment.png)

Insight: **Extreme Greed** and **Fear** generated stronger average profits than **Neutral** and **Extreme Fear**. This suggests traders may benefit when the market is directional or emotionally stretched, but panic-heavy environments appear harder to monetize consistently than optimistic momentum phases.

### 3. Profit Distribution

![PnL Distribution](outputs/plots/pnl_distribution.png)

Insight: The distribution is highly right-skewed with many zero-PnL trades and a small set of outsized winners and losers. This is typical in leveraged or tactical trading activity and means that median performance alone understates the importance of position selection and loss control.

### 4. Outlier Detection by Sentiment

![PnL Outliers by Sentiment](outputs/plots/pnl_outliers_by_sentiment.png)

Insight: All sentiment buckets contain substantial outliers, which implies that regime labels do not cap tail risk. Risk controls should therefore be enforced at the strategy and position-sizing level, not relaxed simply because the market is in a favorable sentiment phase.

### 5. Daily Profit Trend

![Daily PnL Trend](outputs/plots/daily_pnl_trend.png)

Insight: Daily profitability is volatile, with sharp bursts of gains and losses. This points to an event-driven market structure where trader edge likely depends on timing and coin selection more than continuous passive exposure.

### 6. Monthly Profit Trend

![Monthly PnL Trend](outputs/plots/monthly_pnl_trend.png)

Insight: Profitability changes materially across months, reinforcing the need for ongoing monitoring. A model or strategy calibrated on one regime may degrade in another, so production systems should track drift over time.

### 7. Hourly Trading Behavior

![Hourly Trading Behavior](outputs/plots/hourly_trading_behavior.png)

Insight: Average PnL varies by hour, showing that intraday timing matters. A trading desk could use this to align staffing, automation thresholds, or alerting with the hours that historically generated the highest value.

### 8. Trade Size Distribution

![Trade Size Distribution](outputs/plots/trade_size_distribution.png)

Insight: Most trades are relatively small, but the right tail is long. Large trades are infrequent but strategically important because they can dominate realized PnL and risk.

### 9. Long vs Short Performance

![Side Performance](outputs/plots/side_performance.png)

Insight: **SELL** trades outperformed **BUY** trades on both win rate and average PnL, indicating that short-side or de-risking behavior was more effective over this sample. Traders may have been better at taking profits or responding to downside moves than at capturing sustained upside continuation.

### 10. Top Traders

![Top Traders](outputs/plots/top_traders.png)

Insight: Profitability is concentrated in a small subset of accounts. For a quantitative trading team, these accounts are valuable benchmarks for behavioral cloning, risk profiling, and idea generation.

### 11. Coin Performance

![Coin Performance](outputs/plots/coin_performance.png)

Insight: Coin selection matters materially. **AVAX** led active symbols with an average PnL of **239.10**, while **TRUMP** was the weakest active symbol at **-190.01**. Strategy allocation should therefore be symbol-aware rather than sentiment-only.

### 12. Correlation Heatmap

![Correlation Heatmap](outputs/plots/correlation_heatmap.png)

Insight: The numeric correlations are generally modest, which is common in trade-level data. This means nonlinear interactions and categorical behavior likely matter more than simple linear relationships.

## Sentiment Performance Table

| sentiment_classification   |   trades |   average_pnl |   median_pnl |        total_pnl |    total_profit |        total_loss |   win_rate |   loss_rate |   average_trade_size |   profit_factor |   sharpe_like |
|:---------------------------|---------:|--------------:|-------------:|-----------------:|----------------:|------------------:|-----------:|------------:|---------------------:|----------------:|--------------:|
| Unknown                    |        6 |     7078.67   |      8057.25 |  42472           | 42472           |       0           |   1        |   0         |             14778.1  |       nan       |     1.2341    |
| Extreme Greed              |    39992 |       67.8929 |         0    |      2.71517e+06 |     2.98607e+06 | -270900           |   0.464943 |   0.0564863 |              3112.25 |        11.0228  |     0.0885372 |
| Fear                       |    61837 |       54.2904 |         0    |      3.35716e+06 |     3.95075e+06 | -593594           |   0.420768 |   0.061274  |              7816.11 |         6.65564 |     0.0580425 |
| Greed                      |    50303 |       42.7436 |         0    |      2.15013e+06 |     3.20882e+06 |      -1.05869e+06 |   0.384828 |   0.115659  |              5736.88 |         3.03094 |     0.0382997 |
| Extreme Fear               |    21400 |       34.5379 |         0    | 739110           |     1.37543e+06 | -636322           |   0.370607 |   0.115654  |              5349.73 |         2.16154 |     0.0304015 |
| Neutral                    |    37686 |       34.3077 |         0    |      1.29292e+06 |     1.68221e+06 | -389286           |   0.396991 |   0.0848591 |              4782.73 |         4.32126 |     0.0663435 |

## Long vs Short Performance

| side   |   trades |   average_pnl |   median_pnl |   total_pnl |   win_rate |   average_trade_size |
|:-------|---------:|--------------:|-------------:|------------:|-----------:|---------------------:|
| SELL   |   108528 |       60.7138 |     0.213005 | 6.58915e+06 |   0.541243 |              5518.1  |
| BUY    |   102696 |       36.1047 |     0        | 3.70781e+06 |   0.273906 |              5767.69 |

## Best and Worst Symbols

Top active symbols:

| coin    |   trades |   average_pnl |   median_pnl |        total_pnl |   win_rate |   average_trade_size |
|:--------|---------:|--------------:|-------------:|-----------------:|-----------:|---------------------:|
| AVAX    |      202 |       239.096 |     0.000175 |  48297.3         |   0.5      |             1980.77  |
| ENA     |      990 |       219.525 |     0        | 217330           |   0.313131 |             1641.82  |
| @85     |      132 |       200.804 |     0        |  26506.1         |   0.325758 |              371.473 |
| EIGEN   |      330 |       197.063 |     0        |  65030.9         |   0.278788 |             1266     |
| DOGE    |      826 |       178.624 |     0        | 147543           |   0.486683 |             2968.65  |
| SOL     |    10691 |       153.359 |     0        |      1.63956e+06 |   0.394631 |            11699.1   |
| MOODENG |      107 |       151.097 |     0        |  16167.3         |   0.373832 |             1513.61  |
| ZRO     |     1239 |       148.328 |     0        | 183778           |   0.367232 |              979.682 |
| ETHFI   |      311 |       141.251 |     0        |  43929           |   0.398714 |             2474.97  |
| ETH     |    11158 |       118.299 |     0        |      1.31998e+06 |   0.359921 |            10600.6   |

Bottom active symbols:

| coin     |   trades |   average_pnl |   median_pnl |   total_pnl |   win_rate |   average_trade_size |
|:---------|---------:|--------------:|-------------:|------------:|-----------:|---------------------:|
| POPCAT   |     1152 |      -6.87689 |       0      |    -7922.18 |  0.147569  |              697.445 |
| CRV      |      138 |      -9.05596 |       0      |    -1249.72 |  0.326087  |              883.839 |
| NIL      |      226 |     -14.0499  |       0      |    -3175.27 |  0.0752212 |             2132.16  |
| PAXG     |     1265 |     -14.7738  |       0      |   -18688.9  |  0.163636  |             2408.96  |
| KAITO    |      435 |     -20.0808  |       0      |    -8735.14 |  0.23908   |             2064.17  |
| FARTCOIN |     4650 |     -21.6532  |       0      |  -100687    |  0.328387  |             1787.4   |
| ADA      |      581 |     -48.3881  |       0      |   -28113.5  |  0.268503  |             1884.4   |
| S        |      144 |     -60.0337  |     -26.0304 |    -8644.85 |  0.256944  |             1556.83  |
| IO       |      352 |     -62.1986  |       0      |   -21893.9  |  0.164773  |              718.698 |
| TRUMP    |     1920 |    -190.013   |       0      |  -364825    |  0.349479  |             3827.78  |

## Trader-Level Findings

Top 20 profitable traders:

| account                                    |   trades |   average_pnl |   median_pnl |        total_pnl |   win_rate |   average_trade_size |
|:-------------------------------------------|---------:|--------------:|-------------:|-----------------:|-----------:|---------------------:|
| 0xb1231a4a2dd02f2276fa3c5e2a2f3436e6bfed23 |    14733 |     145.482   |      0       |      2.14338e+06 |   0.337134 |             3837.89  |
| 0x083384f897ee0f19899168e3b1bec365f52a9012 |     3818 |     419.128   |      0       |      1.60023e+06 |   0.359612 |            16159.6   |
| 0xbaaaf6571ab7d571043ff1e313a9609a10637864 |    21192 |      44.3641  |      0       | 940164           |   0.467582 |             3210.47  |
| 0x513b8629fe877bb581bf244e326a047b249c4ff1 |    12236 |      68.6844  |      0       | 840423           |   0.401193 |            34396.6   |
| 0xbee1707d6b44d4d52bfe19e41f8a828645437aab |    40184 |      20.8063  |      0       | 836081           |   0.42823  |             1844.21  |
| 0x4acb90e786d897ecffb614dc822eb231b4ffb9f4 |     4356 |     155.589   |      0       | 677747           |   0.486226 |             9084.7   |
| 0x72743ae2822edd658c0c50608fd7c5c501b2afbd |     1590 |     270.035   |      0       | 429356           |   0.345912 |             7216.67  |
| 0x430f09841d65beb3f27765503d0f850b8bce7713 |     1237 |     336.736   |      0       | 416542           |   0.484236 |             2397.82  |
| 0x72c6a4624e1dffa724e6d00d64ceae698af892a0 |     1430 |     281.826   |      0       | 403012           |   0.306294 |             2133.67  |
| 0x75f7eeb85dc639d5e99c78f95393aa9a5f1170d4 |     9893 |      38.3196  |      7.72285 | 379095           |   0.810876 |             2600.78  |
| 0x4f93fead39b70a1824f981a54d4e55b278e9f760 |     7584 |      40.7405  |      0       | 308976           |   0.360364 |            17098.2   |
| 0xbd5fead7180a9c139fa51a103cb6a2ce86ddb5c3 |     2641 |      83.4983  |      0       | 220519           |   0.327527 |             7852.1   |
| 0x420ab45e0bd8863569a5efbb9c05d91f40624641 |      383 |     520.902   |      0       | 199506           |   0.234987 |             5189.37  |
| 0x2c229d22b100a7beb69122eed721cee9b24011dd |     3239 |      52.071   |      0.429   | 168658           |   0.519914 |             3138.89  |
| 0x28736f43f1e871e6aa8b1148d38d4994275d72c4 |    13311 |       9.95153 |      0       | 132465           |   0.438585 |              507.627 |
| 0x92f17e8d81a944691c10e753af1b1baae1a2cd0d |     3052 |      41.4741  |      0       | 126579           |   0.285387 |             3601.69  |
| 0x6d6a4b953f202f8df5bed40692e7fd865318264a |      975 |     111.519   |      0       | 108731           |   0.431795 |              746.726 |
| 0xa0feb3725a9335f49874d7cd8eaad6be45b27416 |    15605 |       6.8121  |      0       | 106303           |   0.345787 |             1273.2   |
| 0x47add9a56df66b524d5e2c1993a43cde53b6ed85 |     8519 |      12.131   |      0       | 103344           |   0.353445 |              517.529 |
| 0xa520ded057a32086c40e7dd6ed4eb8efb82c00e0 |      417 |     174.692   |      8.41883 |  72846.5         |   0.573141 |             2066.69  |

Top 20 losing traders:

| account                                    |   trades |   average_pnl |   median_pnl |   total_pnl |   win_rate |   average_trade_size |
|:-------------------------------------------|---------:|--------------:|-------------:|------------:|-----------:|---------------------:|
| 0x420ab45e0bd8863569a5efbb9c05d91f40624641 |      383 |     520.902   |      0       |    199506   |   0.234987 |             5189.37  |
| 0x2c229d22b100a7beb69122eed721cee9b24011dd |     3239 |      52.071   |      0.429   |    168658   |   0.519914 |             3138.89  |
| 0x28736f43f1e871e6aa8b1148d38d4994275d72c4 |    13311 |       9.95153 |      0       |    132465   |   0.438585 |              507.627 |
| 0x92f17e8d81a944691c10e753af1b1baae1a2cd0d |     3052 |      41.4741  |      0       |    126579   |   0.285387 |             3601.69  |
| 0x6d6a4b953f202f8df5bed40692e7fd865318264a |      975 |     111.519   |      0       |    108731   |   0.431795 |              746.726 |
| 0xa0feb3725a9335f49874d7cd8eaad6be45b27416 |    15605 |       6.8121  |      0       |    106303   |   0.345787 |             1273.2   |
| 0x47add9a56df66b524d5e2c1993a43cde53b6ed85 |     8519 |      12.131   |      0       |    103344   |   0.353445 |              517.529 |
| 0xa520ded057a32086c40e7dd6ed4eb8efb82c00e0 |      417 |     174.692   |      8.41883 |     72846.5 |   0.573141 |             2066.69  |
| 0xae5eacaf9c6b9111fd53034a602c192a04e082ed |      563 |     120.507   |      0       |     67845.6 |   0.408526 |             2979.44  |
| 0x8381e6d82f1affd39a336e143e081ef7620a3b7f |     1911 |      34.2824  |      0       |     65513.7 |   0.330194 |             6279     |
| 0x3f9a0aadc7f04a7c9d75dc1b5a6ddd6e36486cf6 |      332 |     161.133   |      0       |     53496.2 |   0.475904 |             3445.47  |
| 0x23e7a7f8d14b550961925fbfdaa92f5d195ba5bd |     7280 |       6.57765 |      0       |     47885.3 |   0.44272  |             1653.23  |
| 0x8477e447846c758f5a675856001ea72298fd9cb5 |    14998 |       2.92819 |      0       |     43917   |   0.261968 |              820.429 |
| 0xb899e522b5715391ae1d4f137653e7906c5e2115 |     4838 |       4.64831 |      0       |     22488.5 |   0.438611 |            22504.6   |
| 0xaf40fdc468c30116bd3307bcbf4a451a7ebf1deb |      534 |      40.7469  |      0       |     21758.8 |   0.322097 |             8330.19  |
| 0x7f4f299f74eec87806a830e3caa9afa5f2b9db8f |     1559 |       9.55769 |      0       |     14900.4 |   0.452213 |             3748.87  |
| 0x39cef799f8b69da1995852eea189df24eb5cae3c |     3589 |       4.02812 |      0       |     14456.9 |   0.327668 |             4790.58  |
| 0x3998f134d6aaa2b6a5f723806d00fd2bbbbce891 |      815 |     -38.2866  |      0       |    -31203.6 |   0.455215 |             1729.94  |
| 0x271b280974205ca63b716753467d5a371de622ab |     3809 |     -18.492   |      0       |    -70436.2 |   0.301917 |             8893     |
| 0x8170715b3b381dffb7062c0298972d4727a0a63b |     4601 |     -36.4315  |      0       |   -167621   |   0.382743 |             2204.69  |

Consistently profitable traders across all major sentiment regimes:

| account                                    |   average_pnl_across_sentiments |   minimum_average_pnl |   average_trades_per_sentiment |
|:-------------------------------------------|--------------------------------:|----------------------:|-------------------------------:|
| 0xb1231a4a2dd02f2276fa3c5e2a2f3436e6bfed23 |                       184.686   |              12.916   |                         2946.6 |
| 0x4acb90e786d897ecffb614dc822eb231b4ffb9f4 |                       146.845   |              84.9276  |                          871.2 |
| 0x6d6a4b953f202f8df5bed40692e7fd865318264a |                       118.781   |               5.68345 |                          195   |
| 0x2c229d22b100a7beb69122eed721cee9b24011dd |                        58.9766  |              10.4441  |                          647.8 |
| 0xbee1707d6b44d4d52bfe19e41f8a828645437aab |                        23.6236  |               3.33006 |                         8036.8 |
| 0xa0feb3725a9335f49874d7cd8eaad6be45b27416 |                         6.65207 |               1.75348 |                         3121   |

Interpretation: **0xb1231a4a2dd02f2276fa3c5e2a2f3436e6bfed23** is the strongest account by total PnL, while **0x8170715b3b381dffb7062c0298972d4727a0a63b** is the weakest. A hiring manager would likely view this as evidence that trader-specific process differences dominate raw market regime effects.

## Statistical Findings

### Welch T-Test: Fear vs Greed Mean PnL

- Null hypothesis: Average trade PnL is equal in fear and greed regimes.
- Alternative hypothesis: Average trade PnL differs between fear and greed regimes.
- Test statistic: -0.9875
- P-value: 0.323395

Business interpretation: The mean PnL difference between fear and greed regimes is **not statistically significant** at the 5% level. A strategy should not rely on average regime-level PnL alone as proof of edge.

### Mann-Whitney U Test: Fear vs Greed Distribution

- Null hypothesis: The trade PnL distributions are identical in fear and greed regimes.
- Alternative hypothesis: The trade PnL distributions differ between fear and greed regimes.
- Test statistic: 3725766115.0000
- P-value: 0.000954

Business interpretation: The full PnL distributions differ significantly between fear and greed regimes. In practice, regime effects are showing up more in the shape of outcomes and win patterns than in the mean alone.

### Chi-Square Test: Sentiment vs Win Probability

- Null hypothesis: Trade outcome is independent of market sentiment.
- Alternative hypothesis: Trade outcome depends on market sentiment.
- Test statistic: 830.5776
- P-value: 0.000000

Business interpretation: Win probability is strongly associated with market sentiment. This means sentiment should be considered a useful context feature for risk filters, trade qualification, or model inputs.

## Machine Learning Results

The bonus task was framed as a classification problem: predict whether a trade will be profitable (`closed_pnl > 0`). To reduce leakage, models were trained on the earliest 80% of trades and evaluated on the most recent 20%.

| model               |   accuracy |   precision |   recall |   f1_score |   roc_auc | confusion_matrix               |
|:--------------------|-----------:|------------:|---------:|-----------:|----------:|:-------------------------------|
| XGBoost             |   0.559853 |    0.417858 | 0.462531 |   0.439061 |  0.58319  | [[16374, 10138], [8456, 7277]] |
| Decision Tree       |   0.570529 |    0.420008 | 0.402148 |   0.410884 |  0.565659 | [[17775, 8737], [9406, 6327]]  |
| Random Forest       |   0.562812 |    0.386998 | 0.297782 |   0.336578 |  0.545226 | [[19091, 7421], [11048, 4685]] |
| Logistic Regression |   0.548207 |    0.387158 | 0.365601 |   0.376071 |  0.514214 | [[17407, 9105], [9981, 5752]]  |

Best model: **XGBoost** with ROC-AUC **0.5832** and F1 score **0.4391**.

Business interpretation: Predicting profitable trades is feasible with trade metadata and sentiment features, but the achievable lift is moderate. That is realistic for noisy market microstructure data. The stronger production use case is likely ranking or filtering opportunities rather than making hard binary decisions in isolation.

## Limitations

- The provided trading dataset does **not** include a leverage column, so leverage-based analysis requested in the prompt could not be performed directly without fabricating data.
- Holding duration could not be derived because the dataset is trade-level and does not include clear open-close position linkage.
- Profit percentage is based on trade size in USD, which is a practical approximation rather than a true return-on-margin measure.
- A few coin tickers are encoded in non-standard formats such as `@107`, limiting pure asset-level interpretation without metadata mapping.

## Recommendations

1. Use sentiment as a context variable, not a standalone signal.
2. Prioritize symbol selection because coin-level dispersion is larger than sentiment-level average differences.
3. Investigate why SELL trades outperform BUY trades and whether this reflects stronger exit discipline or a structural bearish edge.
4. Benchmark the most consistent profitable traders and codify their behavior into reusable trading rules.
5. Monitor regime drift monthly because profitability changes materially over time.
6. Expand the dataset with leverage, margin usage, and position lifecycle fields to support richer risk-adjusted analysis.

## Strongest Findings for the Hiring Team

1. Sentiment is statistically linked to trade outcomes, but regime labels alone do not explain mean profitability.
2. SELL trades materially outperform BUY trades, indicating a meaningful directional or execution asymmetry.
3. Performance is highly concentrated by trader and coin, making strategy selection more important than broad market timing.
4. Extreme Greed and Fear regimes deliver better average outcomes than Neutral conditions, but Extreme Fear remains difficult to trade well.
5. A time-aware classification model can add predictive value, especially as a decision-support layer rather than a full automation trigger.

## Conclusion

The merged dataset shows that market sentiment provides useful context, but the strongest edge appears to come from execution quality, symbol choice, and trader-specific behavior. For PrimeTrade.ai, the most practical next step would be to combine sentiment with trader archetyping, symbol rotation, and dynamic risk controls rather than treating sentiment as a direct alpha signal.
