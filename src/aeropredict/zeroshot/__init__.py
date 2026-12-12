"""Zero-shot foundation-model RUL through a health index (ADR 013).

Only ``forecasters`` imports foundation-model packages, and only lazily inside each class, so
importing this package works without them.
"""
