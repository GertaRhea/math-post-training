"""Complete the two analysis functions. Each receives already validated input."""


def group_signal(groups):
    """Count all_correct, all_wrong and mixed groups for each training step.

    groups maps (step, question_id) to the binary correctness rewards for that group.
    Return a dict keyed by step. Each value has the three count fields above,
    including zero counts. Count each group once.
    """
    counts = {}
    for (step, _question_id), rewards in groups.items():
        step_counts = counts.setdefault(step, {"all_correct": 0, "all_wrong": 0, "mixed": 0})
        successes = sum(rewards)
        if successes == len(rewards):
            category = "all_correct"
        elif successes == 0:
            category = "all_wrong"
        else:
            category = "mixed"
        step_counts[category] += 1
    return counts


def coverage_transitions(base, grpo):
    """Count retained, gained, lost and neither at the observed eight-draw budget.

    Both inputs map the same question IDs to counts of passing draws. Return
    a dict with all four fields. Also return gained_ids and lost_ids as sorted
    lists to help locate the corresponding rollouts.
    """
    counts = {"retained": 0, "gained": 0, "lost": 0, "neither": 0,
              "gained_ids": [], "lost_ids": []}
    for question_id, old_count in base.items():
        old_passes = old_count > 0
        new_passes = grpo[question_id] > 0
        if old_passes and new_passes:
            counts["retained"] += 1
        elif new_passes:
            counts["gained"] += 1
            counts["gained_ids"].append(question_id)
        elif old_passes:
            counts["lost"] += 1
            counts["lost_ids"].append(question_id)
        else:
            counts["neither"] += 1
    counts["gained_ids"].sort()
    counts["lost_ids"].sort()
    return counts
