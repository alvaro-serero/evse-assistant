# src/evse_assistant/evidence.py
import math

def entropy(probs, base=2.0):
    return -sum(p * math.log(p, base) for p in probs if p > 0)

#print(entropy([0.68, 0.31, 0.12, 0.1]))

def pignistic(masses, frame_size):
    betp = [0.0] * frame_size
    for focal_set, mass in masses.items():
        for element in focal_set:
            betp[element] += mass / len(focal_set)
    return betp

def evse(masses, frame_size):
    return entropy(pignistic(masses, frame_size))

def semantic_entropy(cluster_probs):
    total = sum(cluster_probs)
    return entropy([p / total for p in cluster_probs])