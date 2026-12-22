import csv

from globaltrade.data.mt5_recovery import load_last_saved_tick_msc


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_reads_new_schema(tmp_path):
    write_csv(
        tmp_path / "new.csv",
        ["broker_time_msc"],
        [{"broker_time_msc": "1797638219111"}],
    )

    assert load_last_saved_tick_msc(tmp_path) == 1797638219111


def test_reads_old_schema(tmp_path):
    write_csv(
        tmp_path / "old.csv",
        ["tick_time_msc"],
        [{"tick_time_msc": "1797539479969"}],
    )

    assert load_last_saved_tick_msc(tmp_path) == 1797539479969


def test_selects_latest_timestamp_across_files(tmp_path):
    write_csv(
        tmp_path / "old.csv",
        ["tick_time_msc"],
        [{"tick_time_msc": "1000"}],
    )
    write_csv(
        tmp_path / "new.csv",
        ["broker_time_msc"],
        [{"broker_time_msc": "2000"}],
    )

    assert load_last_saved_tick_msc(tmp_path) == 2000


def test_skips_empty_and_invalid_timestamps(tmp_path):
    write_csv(
        tmp_path / "bad.csv",
        ["broker_time_msc"],
        [
            {"broker_time_msc": ""},
            {"broker_time_msc": "not-a-number"},
            {"broker_time_msc": "0"},
        ],
    )

    assert load_last_saved_tick_msc(tmp_path) is None