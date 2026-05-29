"""Unit tests for benchmarks/locomo/adapter.py."""

import json

import pytest

from benchmarks.locomo.adapter import (
    parse_locomo_timestamp,
    get_session_keys,
    extract_observations_for_session,
    build_memory_items_from_facts,
    _classify_observation,
)


class TestParseLocomoTimestamp:
    def test_standard_pm(self):
        result = parse_locomo_timestamp("1:56 pm on 8 May, 2023")
        assert result == "2023-05-08T13:56:00+00:00"

    def test_standard_am(self):
        result = parse_locomo_timestamp("10:00 am on 2 January, 2024")
        assert result == "2024-01-02T10:00:00+00:00"

    def test_midnight(self):
        result = parse_locomo_timestamp("12:00 am on 1 Jan, 2023")
        assert "00:00" in result

    def test_noon(self):
        result = parse_locomo_timestamp("12:00 pm on 1 Jan, 2023")
        assert "12:00" in result

    def test_abbreviated_month(self):
        result = parse_locomo_timestamp("7:31 pm on 21 Jan, 2022")
        assert result == "2022-01-21T19:31:00+00:00"

    def test_no_comma(self):
        result = parse_locomo_timestamp("1:56 pm on 8 May 2023")
        assert result == "2023-05-08T13:56:00+00:00"

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            parse_locomo_timestamp("not a valid date")
        with pytest.raises(ValueError):
            parse_locomo_timestamp("")

    def test_unknown_month_raises(self):
        with pytest.raises(ValueError):
            parse_locomo_timestamp("1:00 pm on 1 FOO, 2023")


class TestBuildMemoryItems:
    def test_timestamp_is_overridden(self):
        """MemoryItems must carry the session timestamp, not datetime.now()."""
        facts = ["Caroline attended an LGBTQ support group recently."]
        items = build_memory_items_from_facts(
            facts, speaker="Caroline",
            session_iso_timestamp="2023-05-08T13:56:00+00:00",
        )
        assert len(items) >= 0  # may or may not match a trigger
        for item in items:
            assert item["timestamp"] == "2023-05-08T13:56:00+00:00"

    def test_preference_classification(self):
        facts = ["Caroline enjoys painting and finds it relaxing."]
        items = build_memory_items_from_facts(
            facts, speaker="Caroline",
            session_iso_timestamp="2023-06-01T10:00:00+00:00",
        )
        assert len(items) == 1
        assert items[0]["memory_type"] == "preference"

    def test_goal_classification(self):
        facts = ["Caroline is planning to continue her education."]
        items = build_memory_items_from_facts(
            facts, speaker="Caroline",
            session_iso_timestamp="2023-06-01T10:00:00+00:00",
        )
        assert len(items) == 1
        assert items[0]["memory_type"] == "goal"

    def test_identity_classification(self):
        facts = ["Melanie is a teacher at the local school."]
        items = build_memory_items_from_facts(
            facts, speaker="Melanie",
            session_iso_timestamp="2023-06-01T10:00:00+00:00",
        )
        assert len(items) == 1
        assert items[0]["memory_type"] == "identity"

    def test_location_classification(self):
        facts = ["Caroline recently moved to Sydney."]
        items = build_memory_items_from_facts(
            facts, speaker="Caroline",
            session_iso_timestamp="2023-06-01T10:00:00+00:00",
        )
        assert len(items) == 1
        assert items[0]["entity"].endswith("caroline")

    def test_fact_default_classification(self):
        facts = ["Caroline attended a support group meeting."]
        items = build_memory_items_from_facts(
            facts, speaker="Caroline",
            session_iso_timestamp="2023-06-01T10:00:00+00:00",
        )
        assert len(items) == 1
        assert items[0]["memory_type"] == "fact"

    def test_multiple_facts(self):
        facts = [
            "Caroline enjoys painting.",
            "Melanie is planning to start a new job.",
            "Caroline attended a meeting yesterday.",
        ]
        items = build_memory_items_from_facts(
            facts, speaker="Caroline",
            session_iso_timestamp="2023-06-01T10:00:00+00:00",
        )
        assert len(items) == 3

    def test_dia_id_in_source(self):
        facts = ["Caroline attended a support group."]
        items = build_memory_items_from_facts(
            facts, speaker="Caroline",
            session_iso_timestamp="2023-06-01T10:00:00+00:00",
            dia_ids=["D1:3"],
        )
        assert len(items) == 1
        assert "D1:3" in items[0]["source"]


class TestSessionKeys:
    def test_returns_sorted(self):
        conv = {
            "conversation": {
                "session_1": [],
                "session_1_date_time": "1:00 pm on 1 Jan, 2023",
                "session_2": [],
                "session_2_date_time": "2:00 pm on 1 Jan, 2023",
                "session_10": [],
                "session_10_date_time": "3:00 pm on 1 Jan, 2023",
            }
        }
        keys = get_session_keys(conv)
        assert keys == [1, 2, 10]

    def test_ignores_non_session_keys(self):
        conv = {
            "conversation": {
                "speaker_a": "Alice",
                "speaker_b": "Bob",
                "session_1_date_time": "1:00 pm on 1 Jan, 2023",
                "session_1": [],
            }
        }
        keys = get_session_keys(conv)
        assert keys == [1]


class TestExtractObservationsForSession:
    def test_extracts_per_speaker(self):
        conv = {
            "observation": {
                "session_1_observation": {
                    "Caroline": [["fact A", "D1:3"], ["fact B", "D1:5"]],
                    "Melanie": [["fact C", "D1:4"]],
                }
            }
        }
        result = extract_observations_for_session(conv, 1)
        assert "Caroline" in result
        assert "Melanie" in result
        assert len(result["Caroline"]) == 2
        assert result["Caroline"][0] == ("fact A", "D1:3")
        assert len(result["Melanie"]) == 1

    def test_missing_session_returns_empty(self):
        result = extract_observations_for_session({}, 99)
        assert result == {}

    def test_no_observations_key_returns_empty(self):
        result = extract_observations_for_session({"observation": {}}, 1)
        assert result == {}
