"""Ranking accuracy: nDCG@k, MAP@k, P@k and R@k on held-out interactions."""

import numpy as np
import pandas as pd

from recsyslearn import accuracy
from recsyslearn.accuracy import ndcg, precision, recall

# Top-10 lists of a model for 943 users (user, item, rank) and one held-out
# interaction per user (user, item): implicit feedback.
top_k = pd.read_csv("./examples/__assets__/top_k.csv")
test = pd.read_csv("./examples/__assets__/test_dataset.csv")

# The cutoff: only the first k items of every list are evaluated. None is the
# whole list.
for k in (1, 5, 10, None):
    print(f"nDCG@{k}: {ndcg(top_k, test, k=k):.4f}")

# One score per user instead of the mean, e.g. for a significance test or to
# compare groups of users. The result is a Series indexed by user.
per_user = ndcg(top_k, test, k=10, per_user=True)
print(f"\nusers with a hit in the top 10: {(per_user > 0).mean():.1%}")
print(per_user.describe().loc[["mean", "std", "max"]].to_string())

# A bootstrap confidence interval of the mean, from the per-user scores.
rng = np.random.default_rng(0)
means = rng.choice(per_user.to_numpy(), size=(1000, len(per_user))).mean(
    axis=1
)
low, high = np.percentile(means, [2.5, 97.5])
print(f"95% bootstrap interval of nDCG@10: [{low:.4f}, {high:.4f}]")

# Who is evaluated: the users with at least one relevant item. A user of the
# ground truth who received no recommendation scores 0; a user with
# recommendations but no relevant item is left out, because the metric is not
# defined for them.
half = top_k[top_k["user"] % 2 == 0]
value = ndcg(half, test, k=10)
evaluated = len(ndcg(half, test, k=10, per_user=True))
print(f"\nlists for half of the users:        nDCG@10 = {value:.4f}")
total = test["user"].nunique()
print(f"  {evaluated} of {total} users evaluated: no list scores 0")
few = test[test["user"] <= 100]
value = ndcg(top_k, few, k=10)
evaluated = len(ndcg(top_k, few, k=10, per_user=True))
print(f"ground truth for the first 100 users: nDCG@10 = {value:.4f}")
total = top_k["user"].nunique()
print(f"  {evaluated} of {total} users evaluated: the others are left out")

# Explicit feedback: a `rating` column in the ground truth is the graded
# relevance. The files hold implicit feedback, so here a rating from 1 to 5
# is made up for each pair.
rated = test.assign(rating=rng.integers(1, 6, size=len(test)).astype(float))
# With one relevant item per user the grade cancels out in DCG / IDCG, so the
# example also gives every user a second relevant item: the first one of
# their list, graded 1.
first = top_k.loc[top_k["rank"] == 1, ["user", "item"]].assign(rating=1.0)
rated = pd.concat([rated, first]).drop_duplicates(["user", "item"])
# The gain turns a grade into a contribution: linear (the grade itself) or
# exponential (2^grade - 1), which rewards the highest grades much more.
for gain in ("linear", "exponential"):
    value = ndcg(top_k, rated, k=10, gain=gain)
    print(f"graded nDCG@10, {gain:<11} gain: {value:.4f}")

# Mean average precision: the precisions at the positions of the hits, added
# up and divided by min(k, number of relevant items), the default, so that a
# perfect list scores 1, or by the number of relevant items. Relevance is
# binary: every positive rating counts the same. Here the first item of every
# list was made relevant above, and most users have two relevant items, so at
# k = 1 the first scores 1 and the second about 1/2.
# `accuracy.map` is called through its module, not to hide the built-in map.
for normalization in ("truncated", "relevant"):
    value = accuracy.map(top_k, rated, k=1, normalization=normalization)
    print(f"MAP@1, {normalization:<9} normalization: {value:.4f}")

# Precision and recall ignore the order within the first k items. With the
# single held-out item per user of the files, R@k is the share of users whose
# item is in their top k, and P@k is at most 1/k.
for k in (1, 5, 10):
    p_at_k = precision(top_k, test, k=k)
    r_at_k = recall(top_k, test, k=k)
    print(f"P@{k}: {p_at_k:.4f}   R@{k}: {r_at_k:.4f}")

# Recall divides by the number of relevant items by default, the definition
# that libraries share. Dividing by min(k, number of relevant items) instead
# (Liang et al., 2018) lets a perfect list reach 1: on the ratings above,
# most users have two relevant items, and at k = 1 the first item of every
# list is one of them.
for normalization in ("relevant", "truncated"):
    value = recall(top_k, rated, k=1, normalization=normalization)
    print(f"R@1, {normalization:<9} normalization: {value:.4f}")
