from __future__ import annotations

from gps_viewer.app_factory import _manual_scrub_started


def test_slider_synchronization_is_not_a_manual_scrub() -> None:
    assert not _manual_scrub_started(25.0, 25.0, timer_disabled=False)


def test_manual_drag_is_detected_while_playing() -> None:
    assert _manual_scrub_started(125.0, 25.0, timer_disabled=False)


def test_drag_does_not_pause_an_already_paused_player() -> None:
    assert not _manual_scrub_started(125.0, 25.0, timer_disabled=True)
