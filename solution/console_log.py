from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConsoleProgress:
    """
    Log solo por líneas nuevas (append): no usa \\r ni barras que
    sobrescriban texto, para que lo ya impreso no 'salte' al avanzar.
    """

    enabled: bool
    _printed_header: bool = field(default=False, repr=False)

    def line(self, msg: str) -> None:
        if not self.enabled:
            return
        print(msg, flush=True)

    def header(self, title: str) -> None:
        if not self.enabled or self._printed_header:
            return
        self._printed_header = True
        self.line("")
        self.line(title)
        self.line("(Cada linea nueva se agrega abajo; no se borra lo anterior.)")
        self.line("")

    def table_header(self, cols: list[str], widths: list[int]) -> None:
        if not self.enabled:
            return
        parts = [c.ljust(w)[:w] for c, w in zip(cols, widths)]
        self.line(" | ".join(parts))
        self.line("-+-".join("-" * w for w in widths))
