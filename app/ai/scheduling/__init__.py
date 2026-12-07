"""Deterministic scheduling: slots, booking, cancellation, rescheduling.

No LLM is involved here. Agents call this service; it validates every request
and the database enforces no double booking.
"""
