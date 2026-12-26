# Price-anchored shadow v0.1: pre-registration (December 26, 2026)

Why: v0.3 raw bets are 67-81 since Thanksgiving with a best weight of about zero against FanDuel's price. That number was
known before this was written, so past rows can only size the weights. The test is new slates.

Formula: logit(p) = logit(fair price) + w * [logit(model) - logit(fair price)], fair price = both sides de-vigged.
w is one number per model group, fitted by maximum likelihood on graded rows with a normal prior centred on 0, sd 0.25, clipped
to 0..1. A model with no evidence stays near 0, which returns the price. Sacks (one-sided price) are out.
Groups: QB markets use v0.3; receiving and RB rushing yards use v0.7; receptions and TE yards use the add-on.

Card: ANCHOR_BET when anchored probability x decimal price - 1 >= 0.02. It may have no bets. Shadow only; Official, Top 10,
Raw, consensus and add-on rules are unchanged.

Update: refit w only after a graded slate, from the ledger, never during a slate. Rows scored in hindsight (v0.7 and add-on,
Weeks 2-13, each by a fit on earlier weeks) are marked and get half weight.

Success, judged on new slates only, after 200+ rows over 5+ slates: Brier no worse than the fair price, and lower than the
unadjusted model with a player-clustered 95% interval below zero. Until then nothing is promoted.
