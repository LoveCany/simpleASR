from simpleasr.cli import print_progress


def test_audio_progress_shows_processed_and_total_duration(capsys) -> None:
    print_progress("qwen-transcribe", 1, 2, 170.0, 340.0)
    output = capsys.readouterr().err
    assert "00:02:50 / 00:05:40" in output
    assert "1/2 (50%)" in output
