#  Model Design (R2)


## Number of hidden states
**N = 3**

## Justification
1. The observations have three levels (Low / Medium / High), defined by the 33.33rd and 66.67th percentiles of Global_active_power (April 2008).
2. The mean is higher than the median (right-skewed), which suggests short, high-consumption peak periods.
3. Household consumption moves through persistent regimes (night, normal activity, peak). Each regime lasts for a period of time, which is what hidden-state transitions model.
4. N = 2 would merge normal activity with another regime. N >= 4 would produce states that are hard to distinguish with only three observation symbols.
5. If time allows, N = 2 and N = 3 can be compared using the final log-likelihood.

## Expected meaning of each hidden state
| State | Meaning | Expected dominant observation |
|---|---|---|
| S0 - Idle | Night, nobody using appliances | Low |
| S1 - Normal activity | Light appliances and lighting | Medium |
| S2 - Peak | Several appliances used at once (cooking, heating, washing) | High |

Note: these are expectations. The actual meaning of the learned states will be interpreted in R6 after Baum-Welch training.