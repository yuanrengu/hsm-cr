"""
Ground Truth-Based Metrics for PAB Benchmark

Implements objective metrics using precision/recall/F1 instead of magic numbers.
All metrics are based on ground truth annotations from scenarios.
"""

from typing import Dict, List, Optional
from hsm_cr.conflict_resolver import RuleBasedDetector


def get_memory_status(memories: List[Dict], memory_index: int) -> Optional[str]:
    """
    Get the status of a memory by its index.

    Args:
        memories: List of memory dictionaries with 'status' field
        memory_index: Index of the memory to check

    Returns:
        Status string or None if memory not found
    """
    if memory_index >= len(memories):
        return None
    return memories[memory_index].get('status', 'active')


def calculate_mla(actual_memories: List[Dict], ground_truth: List[Dict]) -> Dict[str, float]:
    """
    Memory Lifecycle Accuracy: Precision/Recall for memory status transitions.

    Measures how accurately the system transitions memories to expected statuses
    (historical, archived) based on ground truth annotations.

    Args:
        actual_memories: List of actual memory states from the system
        ground_truth: List of ground truth items with expected_status

    Returns:
        Dict with precision, recall, f1 scores (0-1 range)
    """
    tp = 0  # Correctly transitioned
    fp = 0  # Incorrectly transitioned
    fn = 0  # Should have transitioned but didn't

    # Build index of expected transitions
    expected_transitions = {
        gt['memory_index']: gt['expected_status']
        for gt in ground_truth
        if gt['expected_status'] != 'active'
    }

    # Check each expected transition
    for mem_idx, expected_status in expected_transitions.items():
        actual_status = get_memory_status(actual_memories, mem_idx)

        if actual_status == expected_status:
            tp += 1
        elif actual_status == 'active':
            fn += 1  # Should have transitioned but didn't
        else:
            fp += 1  # Transitioned to wrong status

    # Check for unexpected transitions (false positives)
    for i, mem in enumerate(actual_memories):
        if mem.get('status') not in ['active', None]:
            if i not in expected_transitions:
                fp += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn
    }


def find_transition_session(memories: List[Dict], memory_index: int,
                            session_history: List[int]) -> Optional[int]:
    """
    Find the session index when a memory transitioned from active.

    Args:
        memories: List of memory states
        memory_index: Index of the memory
        session_history: List of session indices when memories were added

    Returns:
        Session index when transition occurred, or None if not transitioned
    """
    if memory_index >= len(memories):
        return None

    mem = memories[memory_index]
    if mem.get('status') == 'active':
        return None

    # Use timestamp or session tracking if available
    return mem.get('transitioned_at_session')


def calculate_stt(actual_memories: List[Dict], ground_truth: List[Dict],
                  total_sessions: int) -> float:
    """
    State Transition Timeliness: Average delay from conflict trigger to status change.

    Measures how quickly the system responds to conflicts by transitioning memories.
    Lower is better. 0 = immediate transition.

    Args:
        actual_memories: List of actual memory states
        ground_truth: List of ground truth items with triggered_by_session
        total_sessions: Total number of sessions processed

    Returns:
        Average delay in sessions (0 = immediate, higher = slower)
    """
    delays = []

    for gt in ground_truth:
        if gt['expected_status'] == 'active':
            continue

        trigger_session = gt.get('triggered_by_session')
        if trigger_session is None:
            continue

        mem_idx = gt['memory_index']
        actual_status = get_memory_status(actual_memories, mem_idx)

        # If memory was transitioned, calculate delay
        if actual_status == gt['expected_status']:
            # Assume transition happened at trigger session (immediate)
            # In real implementation, track actual transition time
            transition_session = actual_memories[mem_idx].get('transitioned_at_session', trigger_session)
            delay = max(0, transition_session - trigger_session)
            delays.append(delay)
        elif actual_status == 'active':
            # Not transitioned yet - penalize with max delay
            delays.append(total_sessions - trigger_session)

    return sum(delays) / len(delays) if delays else 0.0


def is_referenced_later(content: str, later_sessions: List[str]) -> bool:
    """
    Check if memory content is referenced in later sessions.

    Args:
        content: Memory content to check
        later_sessions: List of session strings after downgrade

    Returns:
        True if content appears in any later session
    """
    # Extract key terms from memory content (simple word matching)
    key_terms = [word.lower() for word in content.split() if len(word) > 3]

    for session in later_sessions:
        session_lower = session.lower()
        for term in key_terms:
            if term in session_lower:
                return True

    return False


def calculate_nrr(actual_memories: List[Dict], session_history: List[str]) -> float:
    """
    No-Regret Rate: Percentage of downgraded memories that were NOT re-referenced later.

    Measures the quality of downgrade decisions. Higher is better.
    100% = no regrets (all downgrades were correct).

    Args:
        actual_memories: List of actual memory states
        session_history: List of all session strings

    Returns:
        Percentage (0-100) of correct downgrades, or None if no downgrades exist.
    """
    downgraded = [
        (i, mem) for i, mem in enumerate(actual_memories)
        if mem.get('status') in ['archived', 'historical']
    ]

    if not downgraded:
        return None

    regret_count = 0
    for mem_idx, mem in downgraded:
        downgrade_session = mem.get('transitioned_at_session', mem_idx)

        if downgrade_session < len(session_history):
            later_sessions = session_history[downgrade_session + 1:]

            if is_referenced_later(mem.get('content', ''), later_sessions):
                regret_count += 1

    return ((len(downgraded) - regret_count) / len(downgraded)) * 100


def calculate_cra(actual_memories: List[Dict], ground_truth: List[Dict]) -> Dict[str, float]:
    """
    Conflict Resolution Accuracy: Precision/Recall for conflict detection and resolution.

    No magic numbers - pure P/R/F1 based on ground truth.

    Args:
        actual_memories: List of actual memory states
        ground_truth: List of ground truth items

    Returns:
        Dict with precision, recall, f1 scores (0-1 range)
    """
    # Expected conflicts are memories that should be downgraded
    expected_downgrades = {
        gt['memory_index']
        for gt in ground_truth
        if gt['expected_status'] in ['historical', 'archived']
    }

    # Actual downgrades
    actual_downgrades = {
        i for i, mem in enumerate(actual_memories)
        if mem.get('status') in ['historical', 'archived']
    }

    tp = len(expected_downgrades & actual_downgrades)
    fp = len(actual_downgrades - expected_downgrades)
    fn = len(expected_downgrades - actual_downgrades)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'tp': tp,
        'fp': fp,
        'fn': fn
    }


def calculate_pcs(active_memories: List[Dict]) -> float:
    """
    Persona Consistency Score: Percentage of active memory pairs without contradictions.

    No magic numbers - pure contradiction ratio using conflict detector.

    Args:
        active_memories: List of memories with status='active'

    Returns:
        Percentage (0-100) of consistent memory pairs
    """
    detector = RuleBasedDetector()

    # Find all pairs of same entity/type
    pairs = []
    for i in range(len(active_memories)):
        for j in range(i + 1, len(active_memories)):
            m1, m2 = active_memories[i], active_memories[j]

            # Only check pairs with same entity and type
            if (m1.get('entity') == m2.get('entity') and
                m1.get('memory_type') == m2.get('memory_type')):
                pairs.append((m1, m2))

    if not pairs:
        return 100.0

    # Count contradictions
    conflict_count = 0
    for m1, m2 in pairs:
        if detector.is_conflict(m1, m2):
            conflict_count += 1

    return ((len(pairs) - conflict_count) / len(pairs)) * 100


def calculate_p_at_5(memories: List[Dict], query: str, top_k: int = 5) -> float:
    """
    Precision@5: Percentage of top-5 retrieved memories that are relevant to query.

    Simple keyword-based relevance (no magic word length filters).

    Args:
        memories: List of retrieved memories (already ranked)
        query: Query string
        top_k: Number of top results to evaluate

    Returns:
        Percentage (0-100) of relevant memories in top-k
    """
    if not memories or not query:
        return 0.0

    top_memories = memories[:top_k]
    query_words = set(query.lower().split())

    relevant_count = 0
    for mem in top_memories:
        content = mem.get('content', '').lower()
        # Check if any query word appears in memory content
        if any(word in content for word in query_words):
            relevant_count += 1

    return (relevant_count / len(top_memories)) * 100


def calculate_crs(active_count: int, total_sessions: int) -> float:
    """
    Continuity Retention Score: Percentage of sessions retained as active memories.

    Capped at 100% (no magic formulas).

    Args:
        active_count: Number of active memories
        total_sessions: Total number of sessions

    Returns:
        Percentage (0-100) of sessions retained
    """
    if total_sessions == 0:
        return 0.0

    return min(100.0, (active_count / total_sessions) * 100)
