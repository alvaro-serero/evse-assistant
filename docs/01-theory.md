# Theory in short

A full, beginner-friendly explanation with worked examples (entropy, bits, SE,
evidence theory, pignistic transformation, likely jury questions) is in the
team's explainer document "Understanding entropy, SE and EVSE". This page is
the short version.

**Entropy** measures how spread out a distribution is: H = −Σ p log2 p. It is 0
when one outcome is certain and log2(n) when n outcomes are equally likely. In
bits, it is the average number of yes/no questions needed to guess the outcome.

**Semantic entropy (SE)** samples M answers, groups them by meaning with an NLI
model, sums the answer probabilities per cluster, renormalises the clusters to
sum to 1 and takes the entropy. The renormalisation hides how much probability
the model put on answers we never sampled.

**Evidential semantic entropy (EVSE)** keeps that information. It builds a frame
of discernment Θ (elementary meanings, plus one element for "any other
answer"), represents each cluster as a subset of Θ (a vague answer such as
"queen elizabeth" covers several elements), and assigns masses:

* m(cluster) = Σ p(s|x) over its answers,
* m(Θ) = 1 − Σ p(s|x) over all sampled answers: total ignorance.

The pignistic transformation shares each mass equally among the elements of
its set, BetP(θ) = Σ over A containing θ of m(A)/|A|, and EVSE is the entropy
of BetP. On the paper's running example, SE = 1.55 bits in both scenarios while
EVSE = 1.83 (20% unobserved) and 2.20 (60% unobserved).
