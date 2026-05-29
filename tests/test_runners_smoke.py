"""Smoke tests for all runner-style entry points in benchmarks/.

These tests do NOT verify correctness of the metrics. Their only job is to
catch the bug class that unit tests miss: cross-component API mismatch,
import-time wiring breakage, off-by-one on small inputs, and silent
crashes in CLI main() entry points.

PR #28 found three bugs in pab_runner.py (`store.add(mem)` instead of
`store.add_memory(dict(mem.__dict__))`, etc.) that had been latent in
main for four PRs because every existing test in `tests/` is a unit test
that exercises components in isolation. A smoke test of the runner's
wiring would have caught any of them at PR-review time.

Each runner gets:
  - A class-level smoke test that drives its happy path on the smallest
    possible input.
  - A main()-level smoke test that invokes the CLI with --output-dir/
    --scenarios-dir pointing at tmp_path so I/O does not pollute the
    project tree.

All tests stay under 2s wall-clock and require no model downloads or
network access.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

# Make the project importable regardless of pytest invocation directory.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


# Force matplotlib's non-interactive backend before any plot module imports it.
# Tests that touch plot_long_horizon would otherwise fail in headless CI.
os.environ.setdefault("MPLBACKEND", "Agg")


# --------------------------------------------------------------------------
# Shared test fixtures
# --------------------------------------------------------------------------

# A 2-session preference shift sufficient to exercise the conflict pipeline
# on every runner. We use a pair from the default `opposite_pairs` list so
# the rule-based detector actually fires.
_TINY_PREFERENCE_SESSIONS = [
    "I prefer Java for backend.",
    "Now I prefer Rust for backend.",
]


def _write_minimal_yaml_scenario(scenarios_dir: Path) -> Path:
    """Write one valid PAB scenario YAML under scenarios_dir/preference_shift/.

    Mirrors the format of benchmarks/pab/scenarios/preference_shift/java_to_rust.yaml
    but with only 2 sessions, so end-to-end runs finish in a few hundred ms.
    """
    cat_dir = scenarios_dir / "preference_shift"
    cat_dir.mkdir(parents=True, exist_ok=True)
    yaml_text = """name: "Smoke Test Scenario"
category: "preference_shift"
description: "Minimal 2-session scenario used by smoke tests."
sessions:
  - "I prefer Java for backend."
  - "Now I prefer Rust for backend."
ground_truth:
  - memory_index: 0
    expected_status: "historical"
    triggered_by_session: 1
    reason: "Java -> Rust preference flip"
expected_conflicts:
  - session: 1
    conflicting_memories: [0]
    resolution: "downgrade"
"""
    path = cat_dir / "smoke.yaml"
    path.write_text(yaml_text, encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# benchmark_runner.py — BenchmarkRunner
# --------------------------------------------------------------------------

class TestBenchmarkRunnerSmoke:
    """Wires Prompt-Only / Vector / HM / HSM-CR through a tiny scenario.

    Catches the same shape of bug the pab_runner had: any wiring break
    between BenchmarkRunner and its underlying MemoryStore/Extractor.
    """

    def test_run_scenario_returns_four_method_results(self):
        from benchmarks.benchmark_runner import BenchmarkRunner, BenchmarkResult

        runner = BenchmarkRunner()
        try:
            results = runner.run_scenario(_TINY_PREFERENCE_SESSIONS)
        finally:
            runner.cleanup()

        assert isinstance(results, list)
        assert len(results) == 4, f"expected 4 method results, got {len(results)}"
        method_names = {r.method for r in results}
        assert method_names == {"Prompt-Only", "Vector Memory",
                                "Hierarchical Memory", "HSM-CR"}
        for r in results:
            assert isinstance(r, BenchmarkResult)
            for metric in (r.cra, r.pcs, r.p_at_5, r.crs):
                assert 0.0 <= metric <= 100.0, (
                    f"{r.method}: metric out of [0,100]: {metric}"
                )

    def test_aggregate_results_handles_empty_input(self):
        """Regression for the div-by-zero pattern fixed in pab_runner."""
        from benchmarks.benchmark_runner import BenchmarkRunner

        runner = BenchmarkRunner()
        try:
            agg = runner.aggregate_results({})
        finally:
            runner.cleanup()

        assert isinstance(agg, list)
        assert agg == []  # empty in -> empty out, no crash


# --------------------------------------------------------------------------
# ablation_runner.py — AblationRunner
# --------------------------------------------------------------------------

class TestAblationRunnerSmoke:

    def test_run_variant_full_works(self):
        from benchmarks.ablation_runner import AblationRunner

        runner = AblationRunner()
        try:
            variant = next(v for v in runner.variants if v.name == "HSM-CR (full)")
            store = runner._run_variant(_TINY_PREFERENCE_SESSIONS, variant)
            # Read the store *before* cleanup tears down the temp dir.
            memories = store.all_memories()
        finally:
            runner.cleanup()

        assert len(memories) >= 1, (
            "Full HSM-CR run should leave at least one memory in the store"
        )

    def test_run_variant_no_conflict_works(self):
        """Catches flag-plumbing bugs (enable_conflict=False)."""
        from benchmarks.ablation_runner import AblationRunner

        runner = AblationRunner()
        try:
            variant = next(v for v in runner.variants if v.name == "−Conflict")
            store = runner._run_variant(_TINY_PREFERENCE_SESSIONS, variant)
            memories = store.all_memories()
        finally:
            runner.cleanup()

        # With conflict resolution disabled, both memories should still be active.
        active = [m for m in memories if m.get("status") == "active"]
        assert len(active) == len(memories), (
            "With conflict OFF, no memory should be downgraded"
        )

    def test_metric_helpers_handle_empty_inputs(self):
        """Future-proofs against the same div-by-zero we just fixed elsewhere."""
        from benchmarks.ablation_runner import AblationRunner

        runner = AblationRunner()
        try:
            # All three should return finite numbers, not raise.
            assert isinstance(runner._evaluate_cra([], has_cr=True), float)
            assert isinstance(runner._evaluate_pcs([], has_cr=True), float)
            assert isinstance(runner._evaluate_p_at_5([], "anything"), float)
            assert isinstance(runner._evaluate_crs([], total_sessions=0), float)
        finally:
            runner.cleanup()


# --------------------------------------------------------------------------
# long_horizon_runner.py — LongHorizonRunner
# --------------------------------------------------------------------------

class TestLongHorizonRunnerSmoke:
    """We feed exactly 20 sessions so sample_interval=10 produces 2 sample
    points — enough to exercise the loop without spending seconds.

    main() in this file uses 150 sessions, which is too slow for a smoke
    test and adds no signal beyond what run_experiment() already gives.

    LongHorizonRunner cleans its temp dir via __del__ rather than a
    public cleanup() method, so tests do not need to invoke teardown
    explicitly.
    """

    def test_run_experiment_returns_three_methods_two_samples(self):
        from benchmarks.long_horizon_runner import LongHorizonRunner

        sessions = [
            "I prefer Java." if i % 4 == 0
            else "I like Spring Boot." if i % 4 == 1
            else "Now I prefer Rust." if i % 4 == 2
            else "I am building a finance app."
            for i in range(20)
        ]

        runner = LongHorizonRunner()
        results = runner.run_experiment(sessions)

        assert set(results.keys()) == {"HSM-CR", "Vector Memory", "Hierarchical Memory"}
        for method, points in results.items():
            assert len(points) == 2, f"{method}: expected 2 sample points (rounds 10, 20), got {len(points)}"
            assert points[0].round == 10
            assert points[1].round == 20

    def test_export_json_writes_readable_file(self, tmp_path):
        from benchmarks.long_horizon_runner import LongHorizonRunner

        sessions = ["I prefer Java.", "Now I prefer Rust."] * 10
        runner = LongHorizonRunner()
        results = runner.run_experiment(sessions)
        output = tmp_path / "out.json"
        runner.export_json(results, str(output))

        assert output.exists()
        assert output.stat().st_size > 0
        loaded = json.loads(output.read_text(encoding="utf-8"))
        assert "HSM-CR" in loaded


# --------------------------------------------------------------------------
# plot_long_horizon.py — main()
# --------------------------------------------------------------------------

class TestPlotLongHorizonSmoke:

    def _write_minimal_input(self, json_path: Path) -> None:
        """Schema mirrors what LongHorizonRunner.export_json produces."""
        data = {
            "HSM-CR": [
                {"round": 10, "active_count": 8, "historical_count": 2,
                 "archived_count": 0, "forgotten_count": 0,
                 "avg_active_score": 0.81, "pcs": 100.0, "p_at_5": 95.0},
                {"round": 20, "active_count": 17, "historical_count": 3,
                 "archived_count": 0, "forgotten_count": 0,
                 "avg_active_score": 0.79, "pcs": 100.0, "p_at_5": 90.0},
            ],
            "Vector Memory": [
                {"round": 10, "active_count": 10, "historical_count": 0,
                 "archived_count": 0, "forgotten_count": 0,
                 "avg_active_score": 0.80, "pcs": 99.6, "p_at_5": 80.0},
                {"round": 20, "active_count": 20, "historical_count": 0,
                 "archived_count": 0, "forgotten_count": 0,
                 "avg_active_score": 0.78, "pcs": 99.4, "p_at_5": 78.0},
            ],
            "Hierarchical Memory": [
                {"round": 10, "active_count": 10, "historical_count": 0,
                 "archived_count": 0, "forgotten_count": 0,
                 "avg_active_score": 0.80, "pcs": 99.6, "p_at_5": 70.0},
                {"round": 20, "active_count": 20, "historical_count": 0,
                 "archived_count": 0, "forgotten_count": 0,
                 "avg_active_score": 0.78, "pcs": 99.4, "p_at_5": 72.0},
            ],
        }
        json_path.write_text(json.dumps(data), encoding="utf-8")

    def test_main_generates_three_pngs_at_nonzero_size(self, tmp_path):
        pytest.importorskip("matplotlib")
        from benchmarks import plot_long_horizon

        input_json = tmp_path / "input.json"
        output_dir = tmp_path / "figs"
        self._write_minimal_input(input_json)

        plot_long_horizon.main(input_path=str(input_json), output_dir=str(output_dir))

        for fname in ("active_pool_size.png", "persona_consistency.png",
                      "memory_status_distribution.png"):
            f = output_dir / fname
            assert f.exists(), f"plot {fname} was not written"
            assert f.stat().st_size > 0, f"plot {fname} is empty"


# --------------------------------------------------------------------------
# benchmarks/pab/pab_runner.py — PABRunner + main()
# --------------------------------------------------------------------------

class TestPABRunnerSmoke:
    """This is the test that would have caught the PR #21 bugs."""

    def test_pab_runner_runs_one_scenario_end_to_end(self, tmp_path):
        from benchmarks.pab.pab_runner import PABRunner

        scenarios_dir = tmp_path / "scenarios"
        _write_minimal_yaml_scenario(scenarios_dir)

        runner = PABRunner(scenarios_dir=scenarios_dir)
        assert len(runner.scenarios) == 1, "should have loaded the one smoke scenario"

        aggregated = runner.run_all()

        # Every baseline + HSM-CR must produce a result block.
        assert set(aggregated.keys()) >= {
            "Prompt-Only", "Vector Memory", "Hierarchical Memory", "HSM-CR",
        }
        for method, payload in aggregated.items():
            assert "overall" in payload
            assert isinstance(payload["overall"], dict)

    def test_save_results_writes_valid_json(self, tmp_path):
        from benchmarks.pab.pab_runner import PABRunner

        scenarios_dir = tmp_path / "scenarios"
        _write_minimal_yaml_scenario(scenarios_dir)
        out_path = tmp_path / "results.json"

        runner = PABRunner(scenarios_dir=scenarios_dir)
        runner.run_all()
        runner.save_results(out_path)

        assert out_path.exists()
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        assert "scenario_stats" in loaded
        assert "detailed_results" in loaded
        assert "aggregated_results" in loaded


class TestPABRunnerMain:

    def test_main_runs_with_minimal_scenario_dir(self, tmp_path):
        from benchmarks.pab import pab_runner

        scenarios_dir = tmp_path / "scenarios"
        _write_minimal_yaml_scenario(scenarios_dir)
        output = tmp_path / "main_results.json"

        # Should complete without raising and produce results JSON at our path.
        pab_runner.main(["--scenarios-dir", str(scenarios_dir),
                         "--output", str(output)])

        assert output.exists()
        assert output.stat().st_size > 0


# --------------------------------------------------------------------------
# benchmarks/pab/detector_comparison.py — DetectorComparisonRunner + main()
# --------------------------------------------------------------------------

def _build_test_scenario():
    """One PABScenario for in-process detector comparison tests."""
    from benchmarks.pab.schema import (
        PABScenario, GroundTruthItem, ExpectedConflict,
    )
    return PABScenario(
        name="Smoke Test Scenario",
        category="preference_shift",
        description="Minimal scenario for detector-comparison smoke tests.",
        sessions=[
            "I prefer Java for backend.",
            "Now I prefer Rust for backend.",
        ],
        ground_truth=[
            GroundTruthItem(
                memory_index=0,
                expected_status="historical",
                triggered_by_session=1,
                reason="Java -> Rust preference flip",
            ),
        ],
        expected_conflicts=[
            ExpectedConflict(session=1, conflicting_memories=[0],
                             resolution="downgrade"),
        ],
    )


class TestDetectorComparisonSmoke:

    def test_runner_runs_one_scenario_with_rule_only(self):
        from benchmarks.pab.detector_comparison import DetectorComparisonRunner

        runner = DetectorComparisonRunner(scenarios=[_build_test_scenario()])
        runner.detector_types = ["rule"]  # skip embedding/NLI to keep it offline

        results = runner.run_all()

        assert "rule" in results
        result = results["rule"]
        # DetectorResult has tp/fp/fn/tn fields plus computed precision/recall/f1.
        for attr in ("tp", "fp", "fn", "tn"):
            assert isinstance(getattr(result, attr), int)
        assert 0.0 <= result.precision <= 1.0
        assert 0.0 <= result.recall <= 1.0
        assert 0.0 <= result.f1 <= 1.0

    def test_runner_emits_outputs_to_tmp(self, tmp_path):
        from benchmarks.pab.detector_comparison import DetectorComparisonRunner

        runner = DetectorComparisonRunner(scenarios=[_build_test_scenario()])
        runner.detector_types = ["rule"]
        results = runner.run_all()

        json_path = tmp_path / "cmp.json"
        md_path = tmp_path / "cmp.md"
        runner.save_json(results, json_path)
        runner.render_markdown(results, md_path)

        assert json_path.exists() and json_path.stat().st_size > 0
        assert md_path.exists() and md_path.stat().st_size > 0


class TestDetectorComparisonMain:

    def test_main_with_rule_detector_only(self, tmp_path, monkeypatch):
        """End-to-end CLI smoke. We point --output-dir at tmp_path so
        nothing lands in paper/experiments, and we restrict --detectors
        to 'rule' so no model download is required.

        We also need at least one scenario; the runner will load all
        20 from disk by default. To keep this fast we monkey-patch
        load_scenarios in detector_comparison's namespace to return
        only the smoke scenario.
        """
        from benchmarks.pab import detector_comparison

        scenario = _build_test_scenario()
        monkeypatch.setattr(detector_comparison, "load_scenarios",
                            lambda *args, **kwargs: [scenario])

        rc = detector_comparison.main([
            "--detectors", "rule",
            "--output-dir", str(tmp_path),
        ])
        assert rc == 0
        assert (tmp_path / "conflict_detector_comparison.md").exists()
        assert (tmp_path / "conflict_detector_comparison_data.json").exists()


# --------------------------------------------------------------------------
# benchmarks/theta_sensitivity_runner.py — ThetaSensitivityRunner + main()
# --------------------------------------------------------------------------

class TestThetaSensitivitySmoke:

    def test_synthetic_sweep_shows_phase_transition(self):
        """For a small θ-grid, verify that increasing θ pushes the
        replace-fraction from 1.0 → 0.0. This catches the bug class
        where θ plumbing breaks (e.g., custom ConflictConfig isn't
        actually being used by the resolver).
        """
        from benchmarks.theta_sensitivity_runner import ThetaSensitivityRunner

        runner = ThetaSensitivityRunner(
            scenarios=[_build_test_scenario()],  # 1 scenario; not used by synthetic sweep
            theta_range=[0.0, 0.5],
            noise_levels=[0.0],
        )
        # Override SCORE_GAPS to a single value where we know the answer:
        runner.SCORE_GAPS = [0.10]
        runner.SYNTHETIC_PAIRS_PER_GAP = 5

        rows = runner.run_synthetic_sweep()
        assert len(rows) == 2  # 2 thetas × 1 gap

        # θ=0.0 with Δ=0.10 ⇒ all pairs should go to replace
        low = next(r for r in rows if r["theta"] == 0.0)
        assert low["n_replace"] == 5, low

        # θ=0.5 with Δ=0.10 ⇒ all pairs should go to downgrade
        # (|new - old| ≤ 0.5, so the ≤θ branch takes them)
        high = next(r for r in rows if r["theta"] == 0.5)
        assert high["n_replace"] == 0, high
        assert high["n_downgrade"] == 5, high

    def test_run_one_theta_returns_aggregated_metrics(self):
        from benchmarks.theta_sensitivity_runner import ThetaSensitivityRunner

        runner = ThetaSensitivityRunner(
            scenarios=[_build_test_scenario()],
            theta_range=[0.10],
            noise_levels=[0.0],
        )
        point = runner.run_one_theta(theta=0.10, noise_level=0.0)
        # Sanity-check the dataclass fields are populated.
        assert point.theta == 0.10
        assert point.noise_level == 0.0
        assert 0.0 <= point.cra_f1 <= 1.0
        assert 0.0 <= point.pcs <= 1.0
        assert point.n_archived >= 0
        assert point.n_historical >= 0
        assert point.n_state_transitions == point.n_archived + point.n_historical

    def test_main_with_minimal_inputs(self, tmp_path):
        from benchmarks.theta_sensitivity_runner import main

        scenarios_dir = tmp_path / "scenarios"
        _write_minimal_yaml_scenario(scenarios_dir)
        output_dir = tmp_path / "out"

        rc = main([
            "--scenarios-dir", str(scenarios_dir),
            "--output-dir", str(output_dir),
            "--no-noise",
            "--theta-range", "0.0", "0.10", "0.30",
        ])
        assert rc == 0
        assert (output_dir / "theta_sensitivity_data.json").exists()
        assert (output_dir / "theta_sensitivity_results.md").exists()

        loaded = json.loads(
            (output_dir / "theta_sensitivity_data.json").read_text(encoding="utf-8")
        )
        assert "noise_levels" in loaded
        assert "0.00" in loaded["noise_levels"]
        assert len(loaded["noise_levels"]["0.00"]) == 3  # three θ values
        assert "synthetic_arbitration_grid" in loaded


class TestForgettingSensitivitySmoke:

    def test_run_one_tau_invokes_forgetting_pass(self):
        """A very high τ should force the active memory below the forgetting
        line. This guards against regressions where the runner reports
        forgotten counts without ever calling MemoryStore.apply_forgetting().
        """
        from benchmarks.forgetting_sensitivity_runner import ForgettingSensitivityRunner
        from hsm_cr.config import ExtractorConfig
        from hsm_cr.symbolic_extractor import SymbolicExtractor

        runner = ForgettingSensitivityRunner.__new__(ForgettingSensitivityRunner)
        runner.scenarios = [_build_test_scenario()]
        runner.extractor = SymbolicExtractor(ExtractorConfig(use_llm=False))
        runner.tau_range = [0.99]

        point = runner.run_one_tau(tau=0.99)

        assert point.n_forgotten > 0
        assert point.n_active < point.n_total


class TestPlotThetaSensitivitySmoke:

    def _write_minimal_input(self, json_path: Path) -> None:
        """Schema mirrors theta_sensitivity_runner.save_json output."""
        data = {
            "config": {
                "theta_range": [0.0, 0.10, 0.30],
                "noise_levels": [0.0, 0.10],
                "scenarios": 1,
                "score_gaps": [0.0, 0.10, 0.20],
                "synthetic_pairs_per_gap": 5,
            },
            "noise_levels": {
                "0.00": [
                    {"theta": t, "noise_level": 0.0, "cra_precision": 0.5,
                     "cra_recall": 0.5, "cra_f1": 0.5, "pcs": 0.95,
                     "n_archived": 0, "n_historical": 1,
                     "n_state_transitions": 1, "total_pairs_seen": 2}
                    for t in [0.0, 0.10, 0.30]
                ],
                "0.10": [
                    {"theta": t, "noise_level": 0.10, "cra_precision": 0.0,
                     "cra_recall": 0.0, "cra_f1": 0.0, "pcs": 1.0,
                     "n_archived": 0, "n_historical": 2,
                     "n_state_transitions": 2, "total_pairs_seen": 5}
                    for t in [0.0, 0.10, 0.30]
                ],
            },
            "synthetic_arbitration_grid": [
                {"theta": t, "gap": g, "n_pairs": 5,
                 "n_replace": 5 if g > t else 0,
                 "n_downgrade": 0 if g > t else 5,
                 "n_ignore": 0, "n_coexist": 0}
                for t in [0.0, 0.10, 0.30]
                for g in [0.0, 0.10, 0.20]
            ],
        }
        json_path.write_text(json.dumps(data), encoding="utf-8")

    def test_main_renders_pngs(self, tmp_path):
        pytest.importorskip("matplotlib")
        from benchmarks import plot_theta_sensitivity

        input_json = tmp_path / "input.json"
        output_dir = tmp_path / "figs"
        self._write_minimal_input(input_json)

        plot_theta_sensitivity.main(
            input_path=str(input_json),
            output_dir=str(output_dir),
        )

        for fname in ("theta_vs_cra_pcs.png", "theta_arbitration_grid.png"):
            f = output_dir / fname
            assert f.exists(), f"plot {fname} missing"
            assert f.stat().st_size > 0, f"plot {fname} empty"


# --------------------------------------------------------------------------
# benchmarks/locomo/tau_sensitivity_runner.py — TauSensitivityRunner + main()
# --------------------------------------------------------------------------

class TestTauSensitivitySmoke:
    """Smoke test for the τ sensitivity runner on LoCoMo."""

    def _write_minimal_locomo(self, path):
        """Write a minimal locomo10.json with 1 conversation, 3 sessions."""
        data = [{
            "sample_id": "conv-test",
            "conversation": {
                "speaker_a": "Alice",
                "speaker_b": "Bob",
                "session_1": [],
                "session_1_date_time": "1:00 pm on 1 Jan, 2023",
                "session_2": [],
                "session_2_date_time": "2:00 pm on 1 Mar, 2023",
                "session_3": [],
                "session_3_date_time": "3:00 pm on 1 Jun, 2023",
            },
            "observation": {
                "session_1_observation": {
                    "Alice": [["Alice enjoys hiking.", "D1:1"]],
                },
                "session_2_observation": {
                    "Alice": [["Alice is planning to travel.", "D2:1"]],
                },
                "session_3_observation": {
                    "Alice": [["Alice moved to Sydney.", "D3:1"]],
                },
            },
            "session_summary": {},
            "qa": [],
        }]
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_runner_runs_single_tau(self, tmp_path):
        from benchmarks.locomo.tau_sensitivity_runner import TauSensitivityRunner

        json_path = tmp_path / "locomo10.json"
        self._write_minimal_locomo(json_path)

        runner = TauSensitivityRunner(data_path=str(json_path), tau_range=[0.50])
        results = runner.run_sweep()
        assert len(results) == 1
        # At τ=0.50, some memories should be forgotten (very high threshold)
        assert results[0].n_total > 0

    def test_high_tau_forgets_more_than_low_tau(self, tmp_path):
        from benchmarks.locomo.tau_sensitivity_runner import TauSensitivityRunner

        json_path = tmp_path / "locomo10.json"
        self._write_minimal_locomo(json_path)

        runner = TauSensitivityRunner(data_path=str(json_path), tau_range=[0.05, 0.50])
        results = runner.run_sweep()
        low = results[0]   # τ=0.05
        high = results[1]  # τ=0.50
        assert high.n_forgotten >= low.n_forgotten

    def test_runner_writes_json_and_md(self, tmp_path):
        from benchmarks.locomo.tau_sensitivity_runner import main

        json_path = tmp_path / "locomo10.json"
        self._write_minimal_locomo(json_path)
        out_dir = tmp_path / "out"

        import sys
        old_argv = sys.argv
        try:
            sys.argv = ["runner", "--data-path", str(json_path),
                        "--output-dir", str(out_dir), "--tau-only", "0.20"]
            main()
        finally:
            sys.argv = old_argv

        assert (out_dir / "tau_sensitivity_data.json").exists()
        assert (out_dir / "tau_sensitivity_results.md").exists()


class TestPlotTauSensitivitySmoke:
    """Smoke test for tau sensitivity plotting."""

    def _write_minimal_tau_json(self, path):
        data = {
            "config": {
                "tau_range": [0.10, 0.20, 0.30],
                "fixed_theta": 0.10,
                "n_conversations": 1,
                "dataset": "test",
            },
            "tau_sweep": [
                {"tau": 0.10, "theta": 0.10, "n_forgotten": 0, "n_archived": 0,
                 "n_historical": 0, "n_active": 3, "n_total": 3,
                 "avg_active_score": 0.35, "avg_forgotten_score": 0.0,
                 "avg_archived_score": 0.0, "avg_historical_score": 0.0,
                 "avg_memory_age_days": 60, "max_memory_age_days": 90,
                 "min_memory_age_days": 30, "score_distribution": {},
                 "age_distribution": {"0-30d": 1, "30-90d": 2}},
                {"tau": 0.20, "theta": 0.10, "n_forgotten": 1, "n_archived": 0,
                 "n_historical": 0, "n_active": 2, "n_total": 3,
                 "avg_active_score": 0.30, "avg_forgotten_score": 0.15,
                 "avg_archived_score": 0.0, "avg_historical_score": 0.0,
                 "avg_memory_age_days": 60, "max_memory_age_days": 90,
                 "min_memory_age_days": 30, "score_distribution": {},
                 "age_distribution": {"0-30d": 1, "30-90d": 2}},
                {"tau": 0.30, "theta": 0.10, "n_forgotten": 3, "n_archived": 0,
                 "n_historical": 0, "n_active": 0, "n_total": 3,
                 "avg_active_score": 0.0, "avg_forgotten_score": 0.20,
                 "avg_archived_score": 0.0, "avg_historical_score": 0.0,
                 "avg_memory_age_days": 60, "max_memory_age_days": 90,
                 "min_memory_age_days": 30, "score_distribution": {},
                 "age_distribution": {"0-30d": 1, "30-90d": 2}},
            ],
            "memory_details": [
                {"tau": 0.20, "score": 0.30, "status": "active", "age_days": 30, "memory_type": "fact"},
                {"tau": 0.20, "score": 0.25, "status": "active", "age_days": 60, "memory_type": "preference"},
                {"tau": 0.20, "score": 0.15, "status": "forgotten", "age_days": 90, "memory_type": "fact"},
            ],
        }
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_main_renders_pngs(self, tmp_path):
        pytest.importorskip("matplotlib")
        from benchmarks import plot_tau_sensitivity

        input_json = tmp_path / "input.json"
        output_dir = tmp_path / "figs"
        self._write_minimal_tau_json(input_json)

        plot_tau_sensitivity.main(input_path=str(input_json), output_dir=str(output_dir))

        for fname in ("tau_forgetting_curve.png", "tau_score_distribution.png",
                      "tau_status_by_age.png"):
            f = output_dir / fname
            assert f.exists(), f"plot {fname} missing"
            assert f.stat().st_size > 0, f"plot {fname} empty"
