"""Wake bounds on public AttentionEvent inputs."""

import pytest
from test_inquiry_wire import fixture

from managed_ai_domain_sdk import AttentionConvention, DomainSdkError, check_attention_event


def _check(due, wake):
    event = fixture("AttentionEvent")
    event.update(first_due_at=due, latest_safe_wake=wake)
    convention = AttentionConvention(event["convention_ref"], frozenset(event["protected_roles"]))
    check_attention_event(event, convention=convention)


@pytest.mark.parametrize(
    ("due", "wake"),
    [
        ("00Z", None),
        ("00Z", "00.500Z"),
        ("00.000Z", "00Z"),
        ("00.5Z", "00.500Z"),
        ("00.500Z", "00.5Z"),
        ("00.5Z", "00.50001Z"),
        ("00.123456Z", "00.1234561Z"),
        ("00.9999999Z", "01Z"),
    ],
)
def test_accepts_absent_equal_or_later_wake(due, wake):
    prefix = "2026-12-08T10:00:"
    _check(prefix + due, None if wake is None else prefix + wake)


@pytest.mark.parametrize(
    ("due", "wake"),
    [
        ("00.900Z", "00Z"),
        ("00.50001Z", "00.5Z"),
        ("00.1234561Z", "00.123456Z"),
        ("00.1234568Z", "00.1234567Z"),
        ("01Z", "00.9999999Z"),
    ],
)
def test_refuses_earlier_wake_at_full_wire_precision(due, wake):
    prefix = "2026-12-08T10:00:"
    with pytest.raises(DomainSdkError, match="wake precedes first due"):
        _check(prefix + due, prefix + wake)


@pytest.mark.parametrize(
    ("due", "wake"),
    [
        ("2026-12-08T09:00:00+01:00", "2026-12-08T10:00:00Z"),
        ("2026-12-08T10:00:00Z", "2026-12-32T10:00:00Z"),
    ],
)
def test_refuses_invalid_utc_bounds(due, wake):
    with pytest.raises(DomainSdkError, match="UTC"):
        _check(due, wake)
