# Business insights

The fictional dataset contains 2,000 deliveries, with 1,600 training and 400 held-out rows. Weather is missing in 53 records and traffic in 40. There are 0 duplicate records and 2000 unique IDs.

Training distance and duration correlation is 0.71. The highest average hourly duration is 35.07 minutes at hour 19; the lowest is 27.44 at hour 15. Weather averages range from 29.54 (Clear) to 36.06 minutes (Heavy rain).

The selected model is **Linear engineered**, chosen by training CV. Its test MAE is 4.80 minutes, which describes mean absolute prediction error. The baseline improvement is 43.88%.

Use the estimates to communicate approximate arrival times. Investigate larger subgroup errors with adequate sample sizes before operational changes. The results show associations in fictional data. Traffic and weather are assumed available at order time. Random splitting evaluates held-out records from this dataset; future chronological performance is unknown. Full one-hot encoding and correlated distance/traffic terms limit isolated coefficient interpretation. Permutation scores can be influenced by correlated inputs.
