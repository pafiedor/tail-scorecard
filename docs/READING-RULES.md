# Reading rules

These rules fix the words the README may use about a model against a benchmark. They were fixed before any
backtest on real data.

- "beats" a benchmark: skill above zero with a test p-value below 0.10 in the full sample, and skill still
  above zero when 2021-22 is left out.
- "beats only in 2021-22": the first holds and the second does not.
- "does not beat": anything else.

`tail_scorecard.verdict.verdict` implements them.
