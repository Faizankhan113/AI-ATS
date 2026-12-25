from typing import Protocol

class Alerter(Protocol):
    def send(self, text: str, level: str = "ALERT") -> None: ...
