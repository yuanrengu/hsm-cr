from hsm_cr.episodic_memory import Episode, EpisodicMemory, PersonaMemory


def test_episode_orders_timestamps_by_actual_time():
    memory_a = {
        "memory_id": "m1",
        "memory_type": "fact",
        "content": "A",
        "timestamp": "2026-01-01T10:00:00+08:00",  # 02:00 UTC
        "entity": "user_fact_location",
    }
    memory_b = {
        "memory_id": "m2",
        "memory_type": "fact",
        "content": "B",
        "timestamp": "2026-01-01T03:30:00+00:00",  # 03:30 UTC
        "entity": "user_fact_location",
    }

    episodic = EpisodicMemory()
    episode = episodic.create_episode([memory_a, memory_b], title="timezone-order")

    assert episode.start_time == "2026-01-01T02:00:00+00:00"
    assert episode.end_time == "2026-01-01T03:30:00+00:00"


def test_persona_uses_actual_time_not_lexicographic_time():
    persona = PersonaMemory()
    episode = Episode(
        episode_id="e1",
        title="session",
        memory_ids=["old", "new"],
        summary="",
        start_time="2026-01-01T00:00:00+00:00",
        end_time="2026-01-01T00:00:00+00:00",
    )

    all_memories = [
        {
            "memory_id": "old",
            "memory_type": "fact",
            "entity": "user_fact_location",
            "content": "I live in Auckland.",
            "confidence": 0.9,
            "timestamp": "2026-01-01T09:00:00+00:00",  # newer in absolute time
            "status": "active",
        },
        {
            "memory_id": "new",
            "memory_type": "fact",
            "entity": "user_fact_location",
            "content": "I moved to Sydney.",
            "confidence": 0.9,
            "timestamp": "2026-01-01T10:00:00+02:00",  # older in absolute time
            "status": "active",
        },
    ]

    persona.update_from_episodes([episode], all_memories)
    summary = persona.get_persona_summary()
    assert summary["user_fact_location"]["value"] == "I live in Auckland."
