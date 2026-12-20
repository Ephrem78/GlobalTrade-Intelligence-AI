def simulate_copy_ticks_from(all_ticks, cursor_msc, batch_size):
    """
    Simulate timestamp-inclusive MT5 tick retrieval.

    This is a test double, not a replacement for the real MT5 API.
    """
    matching_ticks = [
        tick for tick in all_ticks
        if tick["time_msc"] >= cursor_msc
    ]

    return matching_ticks[:batch_size]


def simulate_current_collector(all_ticks, initial_cursor, batch_size):
    """
    Simulate the collector's current cursor advancement.
    """
    cursor = initial_cursor
    first_batch = simulate_copy_ticks_from(
        all_ticks,
        cursor,
        batch_size,
    )

    if not first_batch:
        return first_batch, [], cursor

    last_tick_msc = first_batch[-1]["time_msc"]

    if last_tick_msc >= cursor:
        cursor = last_tick_msc

    second_batch = simulate_copy_ticks_from(
        all_ticks,
        cursor,
        batch_size,
    )

    return first_batch, second_batch, cursor


def test_normal_pagination_can_retrieve_newer_ticks():
    ticks = [
        {"time_msc": timestamp}
        for timestamp in range(1000, 1005)
    ]

    first, second, cursor = simulate_current_collector(
        ticks,
        initial_cursor=1000,
        batch_size=3,
    )

    assert [tick["time_msc"] for tick in first] == [
        1000, 1001, 1002
    ]

    assert [tick["time_msc"] for tick in second] == [
        1002, 1003, 1004
    ]

    assert cursor == 1002


def test_same_millisecond_boundary_can_repeat_full_batch():
    ticks = [
        {"time_msc": 2000, "event": event_id}
        for event_id in range(10)
    ]

    first, second, cursor = simulate_current_collector(
        ticks,
        initial_cursor=2000,
        batch_size=5,
    )

    assert len(first) == 5
    assert len(second) == 5

    assert first == second
    assert cursor == 2000


def simulate_copy_ticks_range(all_ticks, start_msc, end_msc):
    """
    Simulate MT5 range retrieval.

    Both boundaries are inclusive in this test model.
    """
    return [
        tick for tick in all_ticks
        if start_msc <= tick["time_msc"] <= end_msc
    ]


def test_range_retrieval_preserves_all_ticks_at_same_millisecond():
    ticks = [
        {"time_msc": 3000, "event": event_id}
        for event_id in range(10)
    ]

    result = simulate_copy_ticks_range(
        ticks,
        start_msc=3000,
        end_msc=3000,
    )

    assert len(result) == 10
    assert result == ticks


def test_adjacent_time_windows_do_not_skip_boundary_ticks():
    ticks = [
        {"time_msc": 4000, "event": "A"},
        {"time_msc": 4000, "event": "B"},
        {"time_msc": 4001, "event": "C"},
        {"time_msc": 4002, "event": "D"},
        {"time_msc": 4003, "event": "E"},
    ]

    first_window = simulate_copy_ticks_range(
        ticks,
        start_msc=4000,
        end_msc=4001,
    )

    second_window = simulate_copy_ticks_range(
        ticks,
        start_msc=4002,
        end_msc=4003,
    )

    combined = first_window + second_window

    assert combined == ticks
    assert len(combined) == len(ticks)


def make_batch_signature(ticks):
    """
    Create a comparable signature for an entire tick batch.

    This uses the same fields as the collector's make_tick_key().
    """
    return tuple(
        (
            int(tick["time_msc"]),
            float(tick["bid"]),
            float(tick["ask"]),
            float(tick["last"]),
            int(tick["volume"]),
            float(tick["volume_real"]),
            int(tick["flags"]),
        )
        for tick in ticks
    )


def test_repeated_full_batch_has_same_signature():
    first_batch = [
        {
            "time_msc": 5000,
            "bid": 2650.10,
            "ask": 2650.20,
            "last": 0.0,
            "volume": 0,
            "volume_real": 0.0,
            "flags": 2,
        },
        {
            "time_msc": 5001,
            "bid": 2650.15,
            "ask": 2650.25,
            "last": 0.0,
            "volume": 0,
            "volume_real": 0.0,
            "flags": 2,
        },
    ]

    repeated_batch = [tick.copy() for tick in first_batch]

    first_signature = make_batch_signature(first_batch)
    repeated_signature = make_batch_signature(repeated_batch)

    assert first_signature == repeated_signature

