"""
PAB Scenario Schema and Loader

Defines the YAML schema for PAB scenarios and provides loading/validation utilities.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import yaml


@dataclass
class GroundTruthItem:
    """Ground truth annotation for a single memory."""
    memory_index: int
    expected_status: str  # "active", "historical", "archived"
    triggered_by_session: Optional[int] = None
    reason: str = ""


@dataclass
class ExpectedConflict:
    """Expected conflict at a specific session."""
    session: int
    conflicting_memories: List[int]
    resolution: str  # "downgrade", "replace", "coexist"


@dataclass
class PABScenario:
    """A single PAB scenario with ground truth."""
    name: str
    category: str
    description: str
    sessions: List[str]
    ground_truth: List[GroundTruthItem]
    expected_conflicts: List[ExpectedConflict]
    file_path: str = ""

    def __post_init__(self):
        """Validate scenario after initialization."""
        if not self.sessions:
            raise ValueError(f"Scenario '{self.name}' has no sessions")

        if self.category not in ["preference_shift", "goal_evolution", "fact_contradiction", "long_horizon"]:
            raise ValueError(f"Invalid category '{self.category}' for scenario '{self.name}'")

        # Validate ground truth indices
        for gt in self.ground_truth:
            if gt.memory_index >= len(self.sessions):
                raise ValueError(
                    f"Ground truth memory_index {gt.memory_index} out of range "
                    f"for scenario '{self.name}' with {len(self.sessions)} sessions"
                )

            if gt.expected_status not in ["active", "historical", "archived"]:
                raise ValueError(
                    f"Invalid expected_status '{gt.expected_status}' in scenario '{self.name}'"
                )

        # Validate expected conflicts
        for conflict in self.expected_conflicts:
            if conflict.session >= len(self.sessions):
                raise ValueError(
                    f"Conflict session {conflict.session} out of range "
                    f"for scenario '{self.name}' with {len(self.sessions)} sessions"
                )

            for mem_idx in conflict.conflicting_memories:
                if mem_idx >= len(self.sessions):
                    raise ValueError(
                        f"Conflicting memory index {mem_idx} out of range "
                        f"for scenario '{self.name}'"
                    )


def load_scenario_from_yaml(yaml_path: Path) -> PABScenario:
    """Load a single scenario from YAML file."""
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)

    # Parse ground truth
    ground_truth = []
    for gt_data in data.get('ground_truth', []):
        ground_truth.append(GroundTruthItem(
            memory_index=gt_data['memory_index'],
            expected_status=gt_data['expected_status'],
            triggered_by_session=gt_data.get('triggered_by_session'),
            reason=gt_data.get('reason', '')
        ))

    # Parse expected conflicts
    expected_conflicts = []
    for conflict_data in data.get('expected_conflicts', []):
        expected_conflicts.append(ExpectedConflict(
            session=conflict_data['session'],
            conflicting_memories=conflict_data['conflicting_memories'],
            resolution=conflict_data['resolution']
        ))

    scenario = PABScenario(
        name=data['name'],
        category=data['category'],
        description=data['description'],
        sessions=data['sessions'],
        ground_truth=ground_truth,
        expected_conflicts=expected_conflicts,
        file_path=str(yaml_path)
    )

    return scenario


def load_scenarios(scenarios_dir: Optional[Path] = None) -> List[PABScenario]:
    """
    Load all PAB scenarios from the scenarios directory.

    Args:
        scenarios_dir: Path to scenarios directory. If None, uses default location.

    Returns:
        List of PABScenario objects, sorted by category and name.
    """
    if scenarios_dir is None:
        # Default to benchmarks/pab/scenarios/
        scenarios_dir = Path(__file__).parent / "scenarios"

    if not scenarios_dir.exists():
        raise FileNotFoundError(f"Scenarios directory not found: {scenarios_dir}")

    scenarios = []

    # Load scenarios from all subdirectories
    for category_dir in scenarios_dir.iterdir():
        if not category_dir.is_dir():
            continue

        for yaml_file in category_dir.glob("*.yaml"):
            try:
                scenario = load_scenario_from_yaml(yaml_file)
                scenarios.append(scenario)
            except Exception as e:
                print(f"Warning: Failed to load {yaml_file}: {e}")

    # Sort by category and name
    scenarios.sort(key=lambda s: (s.category, s.name))

    return scenarios


def get_scenarios_by_category(category: str, scenarios_dir: Optional[Path] = None) -> List[PABScenario]:
    """Load scenarios filtered by category."""
    all_scenarios = load_scenarios(scenarios_dir)
    return [s for s in all_scenarios if s.category == category]


def get_scenario_stats(scenarios: List[PABScenario]) -> Dict:
    """Get statistics about loaded scenarios."""
    stats = {
        'total_scenarios': len(scenarios),
        'by_category': {},
        'total_sessions': 0,
        'total_ground_truth_items': 0,
        'total_expected_conflicts': 0,
    }

    for scenario in scenarios:
        # Count by category
        if scenario.category not in stats['by_category']:
            stats['by_category'][scenario.category] = 0
        stats['by_category'][scenario.category] += 1

        # Aggregate counts
        stats['total_sessions'] += len(scenario.sessions)
        stats['total_ground_truth_items'] += len(scenario.ground_truth)
        stats['total_expected_conflicts'] += len(scenario.expected_conflicts)

    return stats


if __name__ == "__main__":
    # Test loading
    scenarios = load_scenarios()
    stats = get_scenario_stats(scenarios)

    print(f"Loaded {stats['total_scenarios']} scenarios:")
    for category, count in stats['by_category'].items():
        print(f"  {category}: {count}")
    print(f"\nTotal sessions: {stats['total_sessions']}")
    print(f"Total ground truth items: {stats['total_ground_truth_items']}")
    print(f"Total expected conflicts: {stats['total_expected_conflicts']}")
