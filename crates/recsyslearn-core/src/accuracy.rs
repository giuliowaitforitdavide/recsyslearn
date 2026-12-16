//! Accuracy of the ranking: normalized discounted cumulative gain, average precision,
//! precision and recall.
//!
//! # Normalized discounted cumulative gain
//!
//! For a user `u` with recommendation list `L_u` (best first) and relevance `rel_u(i)`
//! taken from the held-out ground truth,
//!
//! ```text
//! DCG@k(u)  = sum_{p=1..min(k, |L_u|)} g(rel_u(L_u[p])) / log2(p + 1)
//! IDCG@k(u) = DCG@k of the user's ground-truth items sorted by decreasing gain
//! nDCG@k(u) = DCG@k(u) / IDCG@k(u)
//! ```
//!
//! with gain `g(r) = r` ([`Gain::Linear`]; Järvelin & Kekäläinen 2002, Wang et al.
//! 2013) or `g(r) = 2^r - 1` ([`Gain::Exponential`]; Burges et al. 2005). With binary
//! relevance both gains coincide and `IDCG@k(u) = sum_{p=1..min(k, |Rel_u|)}
//! 1 / log2(p + 1)` (Krichene & Rendle 2020, Eq. 8).
//!
//! The ideal ranking is built from *all* the judged items of the user, not only from
//! the recommended ones; positions missing from a list shorter than `k` contribute no
//! gain. The metric is undefined (`NaN`) for users without any item of positive gain.
//!
//! # Average precision
//!
//! For a user `u` with recommendation list `L_u` and relevant items `Rel_u` (those of
//! positive relevance in the ground truth; `McSherry` & Najork 2008, Section 2.4; Tamm
//! et al. 2021, Section 4.4),
//!
//! ```text
//! P@p(u)  = |L_u[1..p] ∩ Rel_u| / p
//! AP@k(u) = 1 / x_u * sum_{p=1..min(k, |L_u|)} P@p(u) * 1[L_u[p] ∈ Rel_u]
//! ```
//!
//! with `x_u = min(k, |Rel_u|)` ([`Normalization::Truncated`]) or `x_u = |Rel_u|`
//! ([`Normalization::Relevant`]). Relevance is binary: the grade of a pair only says
//! whether it is positive. The metric is undefined (`NaN`) for users without relevant
//! items.
//!
//! # Precision
//!
//! For a user `u` with recommendation list `L_u` and relevant items `Rel_u`
//! (`McSherry` & Najork 2008, Section 2.1; Tamm et al. 2021, Section 4.1),
//!
//! ```text
//! P@k(u) = |L_u[1..min(k, |L_u|)] ∩ Rel_u| / k
//! ```
//!
//! and, without a cutoff, the denominator is `|L_u|`. Positions missing from a list
//! shorter than `k` are not relevant. Relevance is binary, as for the average precision.
//! The metric is left undefined (`NaN`) for users without relevant items, so that every
//! accuracy metric is averaged over the same users.
//!
//! # Recall
//!
//! For a user `u` with recommendation list `L_u` and relevant items `Rel_u`
//! (`McSherry` & Najork 2008, Section 2.2; Tamm et al. 2021, Section 4.1; Liang et al.
//! 2018, Section 4.2),
//!
//! ```text
//! R@k(u) = |L_u[1..min(k, |L_u|)] ∩ Rel_u| / x_u
//! ```
//!
//! with `x_u = |Rel_u|` ([`Normalization::Relevant`]) or `x_u = min(k, |Rel_u|)`
//! ([`Normalization::Truncated`]). `|Rel_u|` counts every relevant item of the ground
//! truth, recommended or not. The metric is undefined (`NaN`) for users without relevant
//! items.

use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::lists::{GroundTruth, RankedLists};

/// How a relevance grade is turned into a gain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Gain {
    /// `g(r) = r` (Järvelin & Kekäläinen 2002).
    #[default]
    Linear,
    /// `g(r) = 2^r - 1` (Burges et al. 2005), which emphasizes highly relevant items.
    Exponential,
}

impl Gain {
    fn apply(self, relevance: f64) -> f64 {
        match self {
            Self::Linear => relevance,
            // 2^r - 1 cancels for a small r: there, e^(r ln 2) - 1 is computed directly.
            Self::Exponential if relevance < 0.5 => (relevance * std::f64::consts::LN_2).exp_m1(),
            Self::Exponential => relevance.exp2() - 1.0,
        }
    }
}

/// What the average precision and the recall divide by: the number of relevant items,
/// or that number truncated at the cutoff.
///
/// Both make a perfect list score 1 without a cutoff. For the average precision, Tamm
/// et al. (2021, Section 4.4) show that libraries also divide by `k`, which penalizes
/// users with fewer than `k` relevant items; no paper defines it as the average
/// precision, and it is not offered. The default is the one of the average precision;
/// the Python API of the recall defaults to [`Normalization::Relevant`], the definition
/// that every library examined by Tamm et al. (2021, Section 4.1) shares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Normalization {
    /// `min(k, |Rel_u|)`: a perfect list scores 1 at every cutoff, as with nDCG@k. For
    /// the recall, the definition of Liang et al. (2018, Section 4.2).
    #[default]
    Truncated,
    /// `|Rel_u|`, the definition of `McSherry` & Najork (2008), which Tamm et al. call
    /// the original one for the average precision and find in every library for the
    /// recall: relevant items beyond the cutoff lower the score.
    Relevant,
}

/// Discount `1 / log2(p + 1)` of the 1-based positions `1..=len`.
pub(crate) fn log2_discounts(len: usize) -> Vec<f64> {
    (0..len)
        .map(|index| 1.0 / (index as f64 + 2.0).log2())
        .collect()
}

/// nDCG@k of every user; `NaN` for users without any item of positive gain.
///
/// `k = None` evaluates the lists in full.
///
/// # Errors
///
/// Fails when `k` is zero, the two inputs do not describe the same number of users, a
/// relevance is too large for its exponential gain to be a finite number, or the gains
/// of a user are too large for their discounted sum to be one.
pub fn ndcg(
    lists: &RankedLists,
    truth: &GroundTruth,
    k: Option<usize>,
    gain: Gain,
) -> Result<Vec<f64>> {
    check_arguments(lists, truth, k)?;

    if truth
        .all_relevances()
        .iter()
        .any(|&relevance| !gain.apply(relevance).is_finite())
    {
        return Err(Error::invalid(
            "a relevance is too large for the exponential gain: 2^relevance - 1 is not finite \
             (use the linear gain, or rescale the relevance)",
        ));
    }

    let longest_truth = (0..truth.n_users())
        .map(|user| truth.relevances(user).len())
        .max()
        .unwrap_or(0);
    let horizon = lists.max_len().max(longest_truth);
    let discounts = log2_discounts(k.map_or(horizon, |k| k.min(horizon)));

    let scores: Result<Vec<f64>> = (0..lists.n_users())
        .into_par_iter()
        .map(|user| {
            let mut ideal_gains: Vec<f64> = truth
                .relevances(user)
                .iter()
                .map(|&relevance| gain.apply(relevance))
                .filter(|&value| value > 0.0)
                .collect();
            if ideal_gains.is_empty() {
                return Ok(f64::NAN);
            }
            ideal_gains.sort_unstable_by(|a, b| b.total_cmp(a));
            let ideal: f64 = ideal_gains
                .iter()
                .zip(&discounts)
                .map(|(value, discount)| value * discount)
                .sum();

            // With tied scores, the discount of an item is the one it is expected to
            // receive over the orders of its tie.
            let achieved: f64 = lists
                .weighted(user, k, &discounts)
                .map(|(item, discount)| gain.apply(truth.relevance(user, item)) * discount)
                .sum();
            // No list beats the ideal one, but with ties the two sums are not rounded
            // alike: the achieved one adds the mean discount of each tie, the ideal one
            // the discounts one by one. Hence the limit of 1.
            //
            // The sum of no terms is -0.0 in Rust (the IEEE 754 identity of addition), so
            // a user whose list is empty would score -0.0, which prints as "-0.0" and has
            // its sign bit set. Under IEEE 754 -0.0 + 0.0 is +0.0, and every other value is
            // unchanged by the addition.
            // The limit comes first: once a minimum follows it, the compiler may drop
            // the addition, since the sign of a zero does not change a minimum.
            let score = (achieved / ideal).min(1.0) + 0.0;
            // Finite gains can still overflow when added: inf / inf would be NaN, which
            // means "no relevant item" to the caller.
            if ideal.is_finite() && achieved.is_finite() {
                Ok(score)
            } else {
                Err(Error::invalid(
                    "the gains of a user are too large to be added up: rescale the relevance",
                ))
            }
        })
        .collect();
    scores
}

/// AP@k of every user; `NaN` for users without relevant items.
///
/// `k = None` evaluates the lists in full, and the two normalizations then coincide. A
/// pair of the ground truth is relevant when its relevance is positive. With tied scores
/// the result is the mean of AP@k over all the orders of the tied items, obtained with
/// the formula of `McSherry` & Najork (2008, Section 2.4): for the group `V_i` of `n_i`
/// tied items spanning the positions `t_i + 1 ..= t_i + n_i`, with `r_i` relevant items
/// and `R_i` relevant items before it, position `j` of the group adds
///
/// ```text
/// (r_i / n_i) * (R_i + (j - t_i - 1) * (r_i - 1) / (n_i - 1) + 1) / j
/// ```
///
/// where `(r_i - 1) / (n_i - 1)` is taken as 0 for a group of one item, since it
/// multiplies `j - t_i - 1 = 0`.
///
/// # Errors
///
/// Fails when `k` is zero or the two inputs do not describe the same number of users.
pub fn average_precision(
    lists: &RankedLists,
    truth: &GroundTruth,
    k: Option<usize>,
    normalization: Normalization,
) -> Result<Vec<f64>> {
    check_arguments(lists, truth, k)?;
    let scores = (0..lists.n_users())
        .into_par_iter()
        .map(|user| {
            let relevant = relevant_count(truth, user);
            if relevant == 0 {
                return f64::NAN;
            }
            let denominator = match normalization {
                Normalization::Truncated => k.map_or(relevant, |k| k.min(relevant)),
                Normalization::Relevant => relevant,
            };
            let cutoff = k.unwrap_or(usize::MAX);

            let mut sum = 0.0;
            let mut before = 0usize;
            for (start, group) in lists.tie_groups(user, k) {
                let size = group.len();
                let hits = group
                    .iter()
                    .filter(|&&item| truth.relevance(user, item) > 0.0)
                    .count();
                if hits > 0 {
                    let share = hits as f64 / size as f64;
                    let slope = if size > 1 {
                        (hits - 1) as f64 / (size - 1) as f64
                    } else {
                        0.0
                    };
                    for position in start + 1..=(start + size).min(cutoff) {
                        let offset = (position - start - 1) as f64;
                        sum += share * (before as f64 + offset * slope + 1.0) / position as f64;
                    }
                }
                before += hits;
            }
            sum / denominator as f64
        })
        .collect();
    Ok(scores)
}

/// P@k of every user; `NaN` for users without relevant items.
///
/// The denominator is `k`, also for a list shorter than `k`, whose missing positions
/// are not relevant; with `k = None` it is the length of the list, and an empty list
/// scores 0. A pair of the ground truth is relevant when its relevance is positive.
/// With tied scores the result is the mean of P@k over all the orders of the tied
/// items (`McSherry` & Najork 2008, Section 2.1): the number of hits is a sum of a unit
/// weight per position, so [`RankedLists::weighted`] gives every item of the group that
/// the cutoff falls in its probability of being within it.
///
/// # Errors
///
/// Fails when `k` is zero or the two inputs do not describe the same number of users.
pub fn precision(lists: &RankedLists, truth: &GroundTruth, k: Option<usize>) -> Result<Vec<f64>> {
    check_arguments(lists, truth, k)?;
    let ones = unit_weights(lists, k);
    let scores = (0..lists.n_users())
        .into_par_iter()
        .map(|user| {
            if relevant_count(truth, user) == 0 {
                return f64::NAN;
            }
            let denominator = k.unwrap_or_else(|| lists.top(user, None).len());
            if denominator == 0 {
                // No cutoff and no recommendation: 0/0, taken as 0 since an empty list
                // holds no relevant item.
                return 0.0;
            }
            expected_hits(lists, truth, user, k, &ones) / denominator as f64
        })
        .collect();
    Ok(scores)
}

/// R@k of every user; `NaN` for users without relevant items.
///
/// `k = None` evaluates the lists in full, and the two normalizations then coincide. The
/// denominator counts every relevant item of the ground truth, recommended or not, and
/// does not depend on the length of the list: positions missing from a list shorter
/// than `k` add nothing. A pair of the ground truth is relevant when its relevance is
/// positive. With tied scores the result is the mean of R@k over all the orders of the
/// tied items (`McSherry` & Najork 2008, Section 2.2): the denominator does not depend
/// on the order, and the numerator is the expected number of hits, as for [`precision`].
///
/// # Errors
///
/// Fails when `k` is zero or the two inputs do not describe the same number of users.
pub fn recall(
    lists: &RankedLists,
    truth: &GroundTruth,
    k: Option<usize>,
    normalization: Normalization,
) -> Result<Vec<f64>> {
    check_arguments(lists, truth, k)?;
    let ones = unit_weights(lists, k);
    let scores = (0..lists.n_users())
        .into_par_iter()
        .map(|user| {
            let relevant = relevant_count(truth, user);
            if relevant == 0 {
                return f64::NAN;
            }
            let denominator = match normalization {
                Normalization::Truncated => k.map_or(relevant, |k| k.min(relevant)),
                Normalization::Relevant => relevant,
            };
            expected_hits(lists, truth, user, k, &ones) / denominator as f64
        })
        .collect();
    Ok(scores)
}

/// A weight of 1 for every position up to the cutoff, or up to the longest list.
fn unit_weights(lists: &RankedLists, k: Option<usize>) -> Vec<f64> {
    let longest = lists.max_len();
    vec![1.0; k.map_or(longest, |k| k.min(longest))]
}

/// Number of relevant items of `user` in the ground truth.
fn relevant_count(truth: &GroundTruth, user: usize) -> usize {
    truth
        .relevances(user)
        .iter()
        .filter(|&&relevance| relevance > 0.0)
        .count()
}

/// Expected number of relevant items among the first `k` of `user`, over the orders of
/// the tied items; `ones` holds [`unit_weights`].
fn expected_hits(
    lists: &RankedLists,
    truth: &GroundTruth,
    user: usize,
    k: Option<usize>,
    ones: &[f64],
) -> f64 {
    let hits: f64 = lists
        .weighted(user, k, ones)
        .filter(|&(item, _)| truth.relevance(user, item) > 0.0)
        .map(|(_, weight)| weight)
        .sum();
    // The sum of no terms is -0.0 in Rust (the IEEE 754 identity of addition), which
    // has its sign bit set and prints as "-0.0"; -0.0 + 0.0 is +0.0, and every other
    // value is unchanged by the addition.
    hits + 0.0
}

/// Checks shared by the accuracy metrics.
fn check_arguments(lists: &RankedLists, truth: &GroundTruth, k: Option<usize>) -> Result<()> {
    if k == Some(0) {
        return Err(Error::invalid("k must be a positive integer"));
    }
    if lists.n_users() != truth.n_users() {
        return Err(Error::invalid(format!(
            "recommendations describe {} users but the ground truth describes {}",
            lists.n_users(),
            truth.n_users()
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::assert_fails;

    const TOLERANCE: f64 = 1e-6;

    fn close(actual: f64, expected: f64) -> bool {
        (actual - expected).abs() < TOLERANCE
    }

    fn single_user(
        recommended: &[u32],
        relevant: &[u32],
        grades: Option<&[f64]>,
    ) -> (RankedLists, GroundTruth) {
        let lists = RankedLists::new(&vec![0; recommended.len()], recommended, None, 1).unwrap();
        let truth = GroundTruth::new(&vec![0; relevant.len()], relevant, grades, 1).unwrap();
        (lists, truth)
    }

    /// Krichene & Rendle 2020, Eq. 8, on rec = [a, b, c, d, e] and Rel = {b, e, z}:
    /// DCG = 1/log2(3) + 1/log2(6) and IDCG has min(k, 3) terms.
    #[test]
    fn binary_relevance_matches_the_formula() {
        let (lists, truth) = single_user(&[0, 1, 2, 3, 4], &[1, 4, 5], None);
        let dcg = 1.0 / 3f64.log2() + 1.0 / 6f64.log2();
        let idcg3 = 1.0 + 1.0 / 3f64.log2() + 0.5;
        for (k, expected) in [
            (Some(5), dcg / idcg3),
            (Some(10), dcg / idcg3),
            (None, dcg / idcg3),
            (Some(2), (1.0 / 3f64.log2()) / (1.0 + 1.0 / 3f64.log2())),
        ] {
            let score = ndcg(&lists, &truth, k, Gain::Linear).unwrap()[0];
            assert!(close(score, expected), "k={k:?}: {score} != {expected}");
        }
        let at5 = ndcg(&lists, &truth, Some(5), Gain::Linear).unwrap()[0];
        let at2 = ndcg(&lists, &truth, Some(2), Gain::Linear).unwrap()[0];
        assert!(close(at5, 0.477_624));
        assert!(close(at2, 0.386_853));
    }

    /// rec = [a, b, c, d, e], ground truth {a: 3, b: 2, c: 1, x: 3, y: 2}: the ideal
    /// gains are [3, 3, 2, 2, 1] because the ideal uses every judged item.
    #[test]
    fn graded_relevance_matches_the_formula() {
        let grades = [3.0, 2.0, 1.0, 3.0, 2.0];
        let (lists, truth) = single_user(&[0, 1, 2, 3, 4], &[0, 1, 2, 5, 6], Some(&grades));
        // Discounted sum of the first `k` relevances, written out from the definition.
        let discounted = |relevances: [f64; 5], k: usize, exponential: bool| -> f64 {
            relevances[..k]
                .iter()
                .zip([2f64, 3.0, 4.0, 5.0, 6.0])
                .map(|(&r, next)| (if exponential { r.exp2() - 1.0 } else { r }) / next.log2())
                .sum()
        };
        for (k, gain, rounded) in [
            (3, Gain::Linear, 0.808_082),
            (3, Gain::Exponential, 0.727_193),
            (5, Gain::Linear, 0.666_834),
            (5, Gain::Exponential, 0.643_545),
        ] {
            let exponential = gain == Gain::Exponential;
            // The list has relevances [3, 2, 1, 0, 0]; the ideal one [3, 3, 2, 2, 1].
            let expected = discounted([3.0, 2.0, 1.0, 0.0, 0.0], k, exponential)
                / discounted([3.0, 3.0, 2.0, 2.0, 1.0], k, exponential);
            let score = ndcg(&lists, &truth, Some(k), gain).unwrap()[0];
            assert!(
                close(score, expected),
                "k={k} {gain:?}: {score} != {expected}"
            );
            assert!(close(score, rounded));
        }
    }

    #[test]
    fn gains_coincide_on_binary_relevance() {
        let (lists, truth) = single_user(&[3, 1, 2], &[1, 2, 9], None);
        let linear = ndcg(&lists, &truth, Some(3), Gain::Linear).unwrap();
        let exponential = ndcg(&lists, &truth, Some(3), Gain::Exponential).unwrap();
        assert!(close(linear[0], exponential[0]));
    }

    #[test]
    fn short_lists_are_not_padded() {
        let (lists, truth) = single_user(&[7, 1], &[1, 4], None);
        let score = ndcg(&lists, &truth, Some(5), Gain::Linear).unwrap()[0];
        // One hit at position 2 of a list of two; two relevant items, so the ideal has
        // them at positions 1 and 2, whatever the cutoff.
        let expected = (1.0 / 3f64.log2()) / (1.0 + 1.0 / 3f64.log2());
        assert!(close(score, expected));
        assert!(close(score, 0.386_853));
    }

    #[test]
    fn perfect_and_useless_rankings_are_the_bounds() {
        let (lists, truth) = single_user(&[2, 0, 1], &[0, 1, 2], Some(&[2.0, 1.0, 3.0]));
        assert!(close(
            ndcg(&lists, &truth, None, Gain::Exponential).unwrap()[0],
            1.0
        ));
        let (lists, truth) = single_user(&[5, 6], &[0], None);
        assert_eq!(ndcg(&lists, &truth, Some(2), Gain::Linear).unwrap()[0], 0.0);
    }

    #[test]
    fn users_are_scored_independently() {
        // user 0: hit at position 2; user 1: no judged item; user 2: judged but no list.
        let lists = RankedLists::new(&[0, 0, 1], &[1, 2, 1], None, 3).unwrap();
        let truth = GroundTruth::new(&[0, 2], &[2, 5], None, 3).unwrap();
        let scores = ndcg(&lists, &truth, Some(2), Gain::Linear).unwrap();
        assert!(close(scores[0], 1.0 / 3f64.log2()));
        assert!(scores[1].is_nan());
        assert_eq!(scores[2], 0.0);
    }

    #[test]
    fn a_user_without_a_list_scores_positive_zero() {
        // No recommendation at all: the achieved DCG is a sum of no terms.
        let lists = RankedLists::new(&[], &[], None, 1).unwrap();
        let truth = GroundTruth::new(&[0], &[3], None, 1).unwrap();
        let score = ndcg(&lists, &truth, None, Gain::Linear).unwrap()[0];
        assert!(score == 0.0 && score.is_sign_positive());
    }

    #[test]
    fn zero_graded_items_are_not_relevant() {
        let (lists, truth) = single_user(&[0], &[0], Some(&[0.0]));
        assert!(ndcg(&lists, &truth, None, Gain::Linear).unwrap()[0].is_nan());
    }

    /// 2^1024 is not a finite f64: the gain cannot be computed, so the relevance is
    /// refused instead of turning a perfect ranking into NaN.
    #[test]
    fn relevance_too_large_for_the_exponential_gain_is_rejected() {
        let (lists, truth) = single_user(&[0, 1], &[0, 1], Some(&[1024.0, 1.0]));
        assert_fails!(
            ndcg(&lists, &truth, None, Gain::Exponential),
            "too large for the exponential gain"
        );
        assert!(close(
            ndcg(&lists, &truth, None, Gain::Linear).unwrap()[0],
            1.0
        ));
        let (lists, truth) = single_user(&[0, 1], &[0, 1], Some(&[1023.0, 1.0]));
        assert!(close(
            ndcg(&lists, &truth, None, Gain::Exponential).unwrap()[0],
            1.0
        ));
    }

    /// 2^r - 1 is about r ln 2 for a tiny r: it must not be rounded to "not relevant".
    #[test]
    fn tiny_relevance_keeps_its_exponential_gain() {
        let (lists, truth) = single_user(&[0], &[0], Some(&[1e-17]));
        assert!(close(
            ndcg(&lists, &truth, None, Gain::Exponential).unwrap()[0],
            1.0
        ));
    }

    #[test]
    fn users_without_hits_score_positive_zero() {
        let (lists, truth) = single_user(&[5], &[0], None);
        let score = ndcg(&lists, &truth, None, Gain::Linear).unwrap()[0];
        assert!(score == 0.0 && score.is_sign_positive());
    }

    /// `McSherry` & Najork 2008: with tied scores the DCG is its mean over the orders of
    /// the tied items. Items 0 (score 2), 1 and 2 (score 1, tied); only item 2 is relevant.
    #[test]
    fn tied_scores_give_the_expected_ndcg() {
        let lists = RankedLists::from_scores(&[0; 3], &[0, 1, 2], &[2.0, 1.0, 1.0], 1).unwrap();
        let truth = GroundTruth::new(&[0], &[2], None, 1).unwrap();
        // Order (0, 1, 2) puts the hit at position 3, order (0, 2, 1) at position 2.
        let expected = f64::midpoint(1.0 / 4f64.log2(), 1.0 / 3f64.log2());
        let score = ndcg(&lists, &truth, None, Gain::Linear).unwrap()[0];
        assert!(close(score, expected));
        // Cutoff 2: the hit is within it in one order out of two.
        let expected = f64::midpoint(0.0, 1.0 / 3f64.log2());
        let score = ndcg(&lists, &truth, Some(2), Gain::Linear).unwrap()[0];
        assert!(close(score, expected));
        // Cutoff 1: the tie starts after it.
        assert_eq!(ndcg(&lists, &truth, Some(1), Gain::Linear).unwrap()[0], 0.0);
    }

    /// The ideal ranking holds every relevant item, also when there are more of them
    /// than the longest list: one hit at the top against three relevant items.
    #[test]
    fn the_ideal_ranking_is_not_limited_by_the_lists() {
        let lists = RankedLists::new(&[0], &[0], None, 1).unwrap();
        let truth = GroundTruth::new(&[0, 0, 0], &[0, 1, 2], None, 1).unwrap();
        let ideal = 1.0 + 1.0 / 3f64.log2() + 1.0 / 4f64.log2();
        for k in [None, Some(5)] {
            let score = ndcg(&lists, &truth, k, Gain::Linear).unwrap()[0];
            assert!(close(score, 1.0 / ideal));
        }
    }

    /// A list whose ties agree with the relevance is perfect in every order, but the
    /// achieved DCG adds the mean discount of each tie and the ideal one adds the
    /// discounts one by one: the two sums round differently.
    #[test]
    fn a_perfect_list_with_ties_does_not_exceed_one() {
        for n in 1..200u32 {
            let items: Vec<u32> = (0..n).collect();
            let users = vec![0; items.len()];
            let scores = vec![1.0; items.len()];
            let grades = vec![3.0; items.len()];
            let lists = RankedLists::from_scores(&users, &items, &scores, 1).unwrap();
            let truth = GroundTruth::new(&users, &items, Some(&grades), 1).unwrap();
            for k in [None, Some(items.len() / 2 + 1)] {
                let score = ndcg(&lists, &truth, k, Gain::Linear).unwrap()[0];
                assert!(score <= 1.0, "{score} with {n} tied items");
                assert!(close(score, 1.0));
            }
        }
    }

    #[test]
    fn gains_too_large_to_add_are_rejected() {
        // Each gain 2^1023 - 1 is finite, but three of them, discounted, add up to
        // (1 + 0.63 + 0.5) * 2^1023, which is not: the user used to be silently dropped.
        let (lists, truth) = single_user(&[0, 1, 2], &[0, 1, 2], Some(&[1023.0; 3]));
        assert_fails!(
            ndcg(&lists, &truth, None, Gain::Exponential),
            "too large to be added up"
        );
        let (lists, truth) = single_user(&[0, 1, 2], &[0, 1, 2], Some(&[1e308; 3]));
        assert_fails!(
            ndcg(&lists, &truth, None, Gain::Linear),
            "too large to be added up"
        );
        // Two such gains still fit: (1 + 0.63) * 2^1023 is finite.
        let (lists, truth) = single_user(&[0, 1], &[0, 1], Some(&[1023.0; 2]));
        assert_eq!(
            ndcg(&lists, &truth, None, Gain::Exponential).unwrap(),
            vec![1.0]
        );
    }

    /// Ground truth {a, c, f} and list [a, b, c, d, e] (codes 0..=5): hits at positions
    /// 1 and 3, so the precisions at the hits add up to 1 + 2/3 (example of issue #113).
    #[test]
    fn average_precision_matches_the_formula() {
        let (lists, truth) = single_user(&[0, 1, 2, 3, 4], &[0, 2, 5], None);
        let hits = 1.0 + 2.0 / 3.0;
        for normalization in [Normalization::Truncated, Normalization::Relevant] {
            for k in [Some(5), Some(10), None] {
                let score = average_precision(&lists, &truth, k, normalization).unwrap()[0];
                // min(5, 3) = |Rel_u| = 3.
                assert!(close(score, hits / 3.0), "{normalization:?} k={k:?}");
            }
        }
        // Cutoff 2: one hit, at position 1; the two normalizations differ.
        let truncated = average_precision(&lists, &truth, Some(2), Normalization::Truncated);
        assert!(close(truncated.unwrap()[0], 1.0 / 2.0));
        let relevant = average_precision(&lists, &truth, Some(2), Normalization::Relevant);
        assert!(close(relevant.unwrap()[0], 1.0 / 3.0));
    }

    #[test]
    fn average_precision_scores_users_independently() {
        // user 0: one relevant item, hit at position 2; user 1: no relevant item;
        // user 2: a relevant item but no list.
        let lists = RankedLists::new(&[0, 0, 1, 1], &[7, 8, 1, 2], None, 3).unwrap();
        let truth = GroundTruth::new(&[0, 2], &[8, 5], None, 3).unwrap();
        let scores = average_precision(&lists, &truth, Some(5), Normalization::Truncated).unwrap();
        assert!(close(scores[0], 1.0 / 2.0));
        assert!(scores[1].is_nan());
        assert!(scores[2] == 0.0 && scores[2].is_sign_positive());
    }

    #[test]
    fn average_precision_of_a_perfect_list_is_one() {
        let (lists, truth) = single_user(&[0, 1, 2, 3], &[0, 1, 2], None);
        for k in [Some(1), Some(2), Some(3), Some(10), None] {
            let score = average_precision(&lists, &truth, k, Normalization::Truncated).unwrap();
            assert_eq!(score, vec![1.0], "k={k:?}");
        }
        // |Rel_u| does not shrink with the cutoff: 2 hits out of 3 relevant items.
        let score = average_precision(&lists, &truth, Some(2), Normalization::Relevant).unwrap();
        assert!(close(score[0], 2.0 / 3.0));
        // Every item tied and relevant: every order is perfect.
        for n in 1..50u32 {
            let items: Vec<u32> = (0..n).collect();
            let users = vec![0; items.len()];
            let lists = RankedLists::from_scores(&users, &items, &vec![1.0; items.len()], 1);
            let truth = GroundTruth::new(&users, &items, None, 1).unwrap();
            for k in [None, Some(items.len() / 2 + 1)] {
                let score =
                    average_precision(&lists.clone().unwrap(), &truth, k, Normalization::Truncated);
                assert_eq!(score.unwrap(), vec![1.0], "{n} tied items, k={k:?}");
            }
        }
    }

    #[test]
    fn average_precision_ignores_items_of_zero_relevance() {
        // b has relevance 0: only a is relevant, and it is at position 2.
        let (lists, truth) = single_user(&[1, 0], &[0, 1], Some(&[2.0, 0.0]));
        let score = average_precision(&lists, &truth, None, Normalization::Relevant).unwrap();
        assert!(close(score[0], 1.0 / 2.0));
        let (lists, truth) = single_user(&[0], &[0], Some(&[0.0]));
        let score = average_precision(&lists, &truth, None, Normalization::Truncated).unwrap();
        assert!(score[0].is_nan());
    }

    #[test]
    fn average_precision_does_not_pad_short_lists() {
        // A list of two with a hit at position 2; two relevant items, cutoff 5.
        let (lists, truth) = single_user(&[7, 1], &[1, 4], None);
        for normalization in [Normalization::Truncated, Normalization::Relevant] {
            let score = average_precision(&lists, &truth, Some(5), normalization).unwrap();
            assert!(close(score[0], (1.0 / 2.0) / 2.0));
        }
    }

    /// `McSherry` & Najork 2008, Section 2.4, checked against the orders of the tie
    /// enumerated by hand. a and b tied at the top, only a relevant: the orders (a, b)
    /// and (b, a) have AP 1 and 1/2.
    #[test]
    fn average_precision_with_tied_scores_is_the_mean_over_the_orders() {
        let lists = RankedLists::from_scores(&[0; 2], &[0, 1], &[1.0, 1.0], 1).unwrap();
        let truth = GroundTruth::new(&[0], &[0], None, 1).unwrap();
        let score = average_precision(&lists, &truth, None, Normalization::Truncated).unwrap();
        assert!(close(score[0], f64::midpoint(1.0, 1.0 / 2.0)));
        // Cutoff 1: a is within it in one order out of two.
        let score = average_precision(&lists, &truth, Some(1), Normalization::Truncated).unwrap();
        assert!(close(score[0], 1.0 / 2.0));

        // Item 0 (score 3), items 1, 2, 3 tied (score 2), item 4 (score 1); relevant
        // {1, 2, 4}. The non-relevant item of the tie is at position 2, 3 or 4, each in
        // two orders out of six; item 4 is always a hit at position 5, after two hits.
        let scores = [3.0, 2.0, 2.0, 2.0, 1.0];
        let lists = RankedLists::from_scores(&[0; 5], &[0, 1, 2, 3, 4], &scores, 1).unwrap();
        let truth = GroundTruth::new(&[0; 3], &[1, 2, 4], None, 1).unwrap();
        let tie = [
            1.0 / 3.0 + 2.0 / 4.0, // hits at 3 and 4
            1.0 / 2.0 + 2.0 / 4.0, // hits at 2 and 4
            1.0 / 2.0 + 2.0 / 3.0, // hits at 2 and 3
        ];
        let expected = (tie.iter().sum::<f64>() / 3.0 + 3.0 / 5.0) / 3.0;
        let score = average_precision(&lists, &truth, None, Normalization::Truncated).unwrap();
        assert!(close(score[0], expected));
        assert!(close(score[0], 8.0 / 15.0));
        // Cutoff 3: the hits at position 4 and 5 are lost; min(3, 3) = 3.
        let cut = [1.0 / 3.0, 1.0 / 2.0, 1.0 / 2.0 + 2.0 / 3.0];
        let expected = cut.iter().sum::<f64>() / 3.0 / 3.0;
        let score = average_precision(&lists, &truth, Some(3), Normalization::Truncated).unwrap();
        assert!(close(score[0], expected));
        assert!(close(score[0], 2.0 / 9.0));
    }

    #[test]
    fn average_precision_rejects_invalid_arguments() {
        let (lists, truth) = single_user(&[0], &[0], None);
        assert_fails!(
            average_precision(&lists, &truth, Some(0), Normalization::Truncated),
            "k must be a positive integer"
        );
        let other = GroundTruth::new(&[1], &[0], None, 2).unwrap();
        assert_fails!(
            average_precision(&lists, &other, None, Normalization::Relevant),
            "describe 1 users but the ground truth describes 2"
        );
    }

    #[test]
    fn invalid_arguments_are_rejected() {
        let (lists, truth) = single_user(&[0], &[0], None);
        assert_fails!(
            ndcg(&lists, &truth, Some(0), Gain::Linear),
            "k must be a positive integer"
        );
        let other = GroundTruth::new(&[1], &[0], None, 2).unwrap();
        assert_fails!(
            ndcg(&lists, &other, None, Gain::Linear),
            "describe 1 users but the ground truth describes 2"
        );
    }

    /// Ground truth {a, c, f} and list [a, b, c, d, e] (codes 0..=5): hits a and c
    /// (example of issue #118).
    #[test]
    fn precision_matches_the_formula() {
        let (lists, truth) = single_user(&[0, 1, 2, 3, 4], &[0, 2, 5], None);
        for (k, expected) in [
            (Some(5), 2.0 / 5.0),
            (Some(2), 1.0 / 2.0),
            (Some(1), 1.0 / 1.0),
            // Without a cutoff the denominator is the length of the list.
            (None, 2.0 / 5.0),
        ] {
            let score = precision(&lists, &truth, k).unwrap()[0];
            assert!(close(score, expected), "k={k:?}: {score} != {expected}");
        }
    }

    #[test]
    fn precision_keeps_k_in_the_denominator_of_short_lists() {
        // A list of five with two hits, cut at 10: the five missing positions are not
        // relevant (McSherry & Najork 2008, Section 2.1, with k beyond the list).
        let (lists, truth) = single_user(&[0, 1, 2, 3, 4], &[0, 2, 5], None);
        let score = precision(&lists, &truth, Some(10)).unwrap()[0];
        assert!(close(score, 2.0 / 10.0));
    }

    #[test]
    fn precision_scores_users_independently() {
        // user 0: list [7, 8], relevant {8}; user 1: no relevant item; user 2: a
        // relevant item but no list.
        let lists = RankedLists::new(&[0, 0, 1, 1], &[7, 8, 1, 2], None, 3).unwrap();
        let truth = GroundTruth::new(&[0, 2], &[8, 5], None, 3).unwrap();
        let scores = precision(&lists, &truth, Some(5)).unwrap();
        assert!(close(scores[0], 1.0 / 5.0));
        assert!(scores[1].is_nan());
        assert!(scores[2] == 0.0 && scores[2].is_sign_positive());
        // Without a cutoff the empty list of user 2 is 0/0, taken as 0.
        let scores = precision(&lists, &truth, None).unwrap();
        assert!(close(scores[0], 1.0 / 2.0));
        assert!(scores[1].is_nan());
        assert!(scores[2] == 0.0 && scores[2].is_sign_positive());
    }

    #[test]
    fn precision_ignores_items_of_zero_relevance() {
        // b has relevance 0: only a is relevant.
        let (lists, truth) = single_user(&[1, 0], &[0, 1], Some(&[2.0, 0.0]));
        assert!(close(
            precision(&lists, &truth, None).unwrap()[0],
            1.0 / 2.0
        ));
        let (lists, truth) = single_user(&[0], &[0], Some(&[0.0]));
        assert!(precision(&lists, &truth, None).unwrap()[0].is_nan());
    }

    /// `McSherry` & Najork 2008, Section 2.1: the group of ties that straddles the
    /// cutoff contributes its expected number of relevant items within the cutoff,
    /// checked against the orders of the tie enumerated by hand.
    #[test]
    fn precision_with_tied_scores_is_the_mean_over_the_orders() {
        // a and b tied at the top, only a relevant.
        let lists = RankedLists::from_scores(&[0; 2], &[0, 1], &[1.0, 1.0], 1).unwrap();
        let truth = GroundTruth::new(&[0], &[0], None, 1).unwrap();
        for (k, expected) in [
            (Some(1), 1.0 / 2.0),
            (Some(2), 1.0 / 2.0),
            (None, 1.0 / 2.0),
        ] {
            let score = precision(&lists, &truth, k).unwrap()[0];
            assert!(close(score, expected), "k={k:?}");
        }

        // Item 0 (score 3), items 1, 2, 3 tied (score 2), item 4 (score 1); relevant
        // {1, 2, 4}. The non-relevant item of the tie is at position 2, 3 or 4 in a
        // third of the orders each.
        let scores = [3.0, 2.0, 2.0, 2.0, 1.0];
        let lists = RankedLists::from_scores(&[0; 5], &[0, 1, 2, 3, 4], &scores, 1).unwrap();
        let truth = GroundTruth::new(&[0; 3], &[1, 2, 4], None, 1).unwrap();
        // Cutoff 2: one slot of the tie; a hit unless item 3 takes it.
        let score = precision(&lists, &truth, Some(2)).unwrap()[0];
        assert!(close(score, (2.0 / 3.0) / 2.0));
        // Cutoff 3: two slots; two hits when item 3 is at position 4, one otherwise.
        let expected = (2.0 + 1.0 + 1.0) / 3.0 / 3.0;
        let score = precision(&lists, &truth, Some(3)).unwrap()[0];
        assert!(close(score, expected));
        assert!(close(score, (2.0 * 2.0 / 3.0) / 3.0));
        // Cutoffs at the end of a group do not depend on the order.
        assert!(close(
            precision(&lists, &truth, Some(4)).unwrap()[0],
            2.0 / 4.0
        ));
        assert!(close(
            precision(&lists, &truth, Some(5)).unwrap()[0],
            3.0 / 5.0
        ));
        assert!(close(
            precision(&lists, &truth, Some(8)).unwrap()[0],
            3.0 / 8.0
        ));
    }

    #[test]
    fn precision_rejects_invalid_arguments() {
        let (lists, truth) = single_user(&[0], &[0], None);
        assert_fails!(
            precision(&lists, &truth, Some(0)),
            "k must be a positive integer"
        );
        let other = GroundTruth::new(&[1], &[0], None, 2).unwrap();
        assert_fails!(
            precision(&lists, &other, None),
            "describe 1 users but the ground truth describes 2"
        );
    }

    /// Ground truth {a, c, f} and list [a, b, c, d, e] (codes 0..=5): hits a and c
    /// (example of issue #119).
    #[test]
    fn recall_matches_the_formula() {
        let (lists, truth) = single_user(&[0, 1, 2, 3, 4], &[0, 2, 5], None);
        for normalization in [Normalization::Truncated, Normalization::Relevant] {
            for k in [Some(5), Some(10), None] {
                // min(5, 3) = |Rel_u| = 3.
                let score = recall(&lists, &truth, k, normalization).unwrap()[0];
                assert!(close(score, 2.0 / 3.0), "{normalization:?} k={k:?}");
            }
        }
        // Cutoff 2: one hit; |Rel_u| = 3 but min(2, 3) = 2.
        let relevant = recall(&lists, &truth, Some(2), Normalization::Relevant).unwrap();
        assert!(close(relevant[0], 1.0 / 3.0));
        let truncated = recall(&lists, &truth, Some(2), Normalization::Truncated).unwrap();
        assert!(close(truncated[0], 1.0 / 2.0));
    }

    #[test]
    fn recall_counts_relevant_items_that_are_not_recommended() {
        // Two relevant items, one of them never recommended: half of them are found.
        let (lists, truth) = single_user(&[0, 1], &[0, 9], None);
        let score = recall(&lists, &truth, None, Normalization::Relevant).unwrap()[0];
        assert!(close(score, 1.0 / 2.0));
    }

    #[test]
    fn recall_keeps_its_denominator_for_short_lists() {
        // A list of two with one hit, four relevant items, cutoff 5: the truncated
        // denominator is min(5, 4) = 4, not min(2, 4).
        let (lists, truth) = single_user(&[7, 1], &[1, 2, 3, 4], None);
        for normalization in [Normalization::Truncated, Normalization::Relevant] {
            let score = recall(&lists, &truth, Some(5), normalization).unwrap()[0];
            assert!(close(score, 1.0 / 4.0), "{normalization:?}");
        }
    }

    #[test]
    fn recall_scores_users_independently() {
        // user 0: list [7, 8], relevant {8}; user 1: no relevant item; user 2: a
        // relevant item but no list.
        let lists = RankedLists::new(&[0, 0, 1, 1], &[7, 8, 1, 2], None, 3).unwrap();
        let truth = GroundTruth::new(&[0, 2], &[8, 5], None, 3).unwrap();
        for k in [Some(5), None] {
            let scores = recall(&lists, &truth, k, Normalization::Relevant).unwrap();
            assert!(close(scores[0], 1.0));
            assert!(scores[1].is_nan());
            assert!(scores[2] == 0.0 && scores[2].is_sign_positive());
        }
    }

    #[test]
    fn recall_ignores_items_of_zero_relevance() {
        // b has relevance 0: only a is relevant, and it is found.
        let (lists, truth) = single_user(&[1, 0], &[0, 1], Some(&[2.0, 0.0]));
        let score = recall(&lists, &truth, None, Normalization::Relevant).unwrap()[0];
        assert!(close(score, 1.0));
        let (lists, truth) = single_user(&[0], &[0], Some(&[0.0]));
        let score = recall(&lists, &truth, None, Normalization::Truncated).unwrap()[0];
        assert!(score.is_nan());
    }

    /// `McSherry` & Najork 2008, Section 2.2, checked against the orders of the tie
    /// enumerated by hand.
    #[test]
    fn recall_with_tied_scores_is_the_mean_over_the_orders() {
        // a and b tied at the top, only a relevant.
        let lists = RankedLists::from_scores(&[0; 2], &[0, 1], &[1.0, 1.0], 1).unwrap();
        let truth = GroundTruth::new(&[0], &[0], None, 1).unwrap();
        for (k, expected) in [
            (Some(1), 1.0 / 2.0),
            (Some(2), 1.0),
            (Some(4), 1.0),
            (None, 1.0),
        ] {
            let score = recall(&lists, &truth, k, Normalization::Relevant).unwrap()[0];
            assert!(close(score, expected), "k={k:?}");
        }

        // Item 0 (score 3), items 1, 2, 3 tied (score 2), item 4 (score 1); relevant
        // {1, 2, 4}. Cutoff 3: two hits when item 3 is at position 4, one otherwise.
        let scores = [3.0, 2.0, 2.0, 2.0, 1.0];
        let lists = RankedLists::from_scores(&[0; 5], &[0, 1, 2, 3, 4], &scores, 1).unwrap();
        let truth = GroundTruth::new(&[0; 3], &[1, 2, 4], None, 1).unwrap();
        let hits = (2.0 + 1.0 + 1.0) / 3.0;
        let score = recall(&lists, &truth, Some(3), Normalization::Relevant).unwrap()[0];
        assert!(close(score, hits / 3.0));
        // Cutoff 2: one slot of the tie; min(2, 3) = 2.
        let score = recall(&lists, &truth, Some(2), Normalization::Truncated).unwrap()[0];
        assert!(close(score, (2.0 / 3.0) / 2.0));
    }

    #[test]
    fn recall_rejects_invalid_arguments() {
        let (lists, truth) = single_user(&[0], &[0], None);
        assert_fails!(
            recall(&lists, &truth, Some(0), Normalization::Relevant),
            "k must be a positive integer"
        );
        let other = GroundTruth::new(&[1], &[0], None, 2).unwrap();
        assert_fails!(
            recall(&lists, &other, None, Normalization::Truncated),
            "describe 1 users but the ground truth describes 2"
        );
    }
}
