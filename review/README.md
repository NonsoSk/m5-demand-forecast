# Review

`forecast_under_review.md` is a forecast write-up of the kind that is often
submitted for review: a reasonable model, evaluated in a way that does not match how
it is used, with a stock rule that is not tied to a service level.

It was written to show these mistakes, then built exactly as it describes
(`scripts/reproduce_review.py`), and its figures were filled in from that run. So
every number in it is real for the method it describes, and the review can check
them. The script also scores the same model the way it would actually be used: as a
28-day forecast of the held-out test window.

`review_memo.pdf` is the review. Its numbers come from `outputs/review.json` and
`outputs/test.json` through `reports/generated/numbers.tex`.
