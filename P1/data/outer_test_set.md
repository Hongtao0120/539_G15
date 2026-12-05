# Outer test set

The outer set tests extrapolation: how the models behave just outside the parameter range they were trained on.

**Training box:** delta 0.60-0.90, epsilonM 0.0375-0.0625, D 0.5-1.5.

**Design (18 cases).** In each case one parameter lies outside the box and the other two lie inside it. The outside
parameter is at most 2.5 % of its range beyond the box edge (for example delta up to 0.9075, D down to 0.475).
Each of the 6 directions (delta, epsilonM and D, each below and above the box) has 3 cases.

**Why this set replaces the earlier outer set.** The earlier 20 outer cases lay 3-46 % of a range outside the box,
some with two parameters outside at once, and the directions were not balanced, so their errors mixed very different
levels of extrapolation. In the new set every case has one parameter outside, by a small known distance, with the
same number of cases in every direction.

**Data.** Campaign folder `lhs18_outer_q1`, case names `outer_00` ... `outer_17`. These are new solver runs that
reuse the earlier case names: delete the old `outer_*` data (folder `lhs20_outer_q1`) from the raw data and from the
cache before building the cache again, so that no old case is used by mistake.

| Case | Parameter outside | Side | Distance outside (% of range) | delta | epsilonM | D |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| outer_00 | delta | low | 2.4 | 0.5927 | 0.04739 | 0.989 |
| outer_01 | delta | low | 1.5 | 0.5955 | 0.05736 | 0.6588 |
| outer_02 | delta | low | 0.3 | 0.5991 | 0.04091 | 1.1844 |
| outer_03 | delta | high | 2.0 | 0.9059 | 0.06117 | 0.5862 |
| outer_04 | delta | high | 0.8 | 0.9023 | 0.05401 | 1.0695 |
| outer_05 | delta | high | 1.5 | 0.9046 | 0.04042 | 0.8365 |
| outer_06 | epsilonM | low | 1.7 | 0.7601 | 0.03708 | 1.3507 |
| outer_07 | epsilonM | low | 1.0 | 0.8196 | 0.03725 | 0.5319 |
| outer_08 | epsilonM | low | 2.0 | 0.6972 | 0.03701 | 0.8944 |
| outer_09 | epsilonM | high | 1.6 | 0.6563 | 0.06289 | 1.2122 |
| outer_10 | epsilonM | high | 2.1 | 0.8645 | 0.06302 | 0.8629 |
| outer_11 | epsilonM | high | 0.8 | 0.7998 | 0.06269 | 0.557 |
| outer_12 | D | low | 0.8 | 0.6473 | 0.05418 | 0.4924 |
| outer_13 | D | low | 1.4 | 0.7913 | 0.0473 | 0.4862 |
| outer_14 | D | low | 2.1 | 0.8614 | 0.04493 | 0.4794 |
| outer_15 | D | high | 0.3 | 0.7396 | 0.05929 | 1.5032 |
| outer_16 | D | high | 2.3 | 0.6363 | 0.04168 | 1.5226 |
| outer_17 | D | high | 1.6 | 0.7152 | 0.05271 | 1.5155 |

