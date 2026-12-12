"""Shared case notes: every agent writes what it found, later agents read it."""


class CaseNotes:
    def __init__(self):
        self.entries: list[dict] = []

    def add(self, agent: str, key: str, value) -> None:
        self.entries.append({"agent": agent, "key": key, "value": value})

    def snapshot(self) -> list[dict]:
        return list(self.entries)
