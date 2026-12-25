from decimal import Decimal, ROUND_DOWN
from typing import List, Optional, Tuple

Q8 = Decimal("0.00000001")
Entry = Tuple[str, str, Decimal]


def split_funding(amount: Decimal, entries: List[Entry], rate: Optional[Decimal] = None,
                  price: Optional[Decimal] = None) -> Tuple[str, List[dict], str]:
    entries = [e for e in entries if e[2] > 0]
    if not entries:
        return "UNALLOCATED", [], "ledger shows no open position at the funding time"
    sides = {e[1] for e in entries}

    if len(sides) == 1:
        total_qty = sum(e[2] for e in entries)
        raw = [(e, amount * e[2] / total_qty) for e in entries]
        status, detail = "ALLOCATED", "split by quantity (single side)"
    else:
        if rate is None or price is None:
            return "UNALLOCATED", [], "both sides held but funding rate / mark price unavailable"
        theo = [(e, -(Decimal(1) if e[1] == "LONG" else Decimal(-1)) * e[2] * price * rate)
                for e in entries]
        theo_sum = sum(t for _, t in theo)
        if abs(theo_sum) > Decimal("1e-9"):
            scale = amount / theo_sum
            raw = [(e, t * scale) for e, t in theo]
            status, detail = "ALLOCATED", "split by signed notional (both sides held)"
        else:
            raw = theo
            status, detail = "ALLOCATED_APPROX", "sides offset; theoretical amounts used, remainder to largest"

    shares = [(e, s.quantize(Q8, rounding=ROUND_DOWN)) for e, s in raw]
    remainder = amount.quantize(Q8) - sum(s for _, s in shares)
    if remainder != 0 and shares:
        i = max(range(len(shares)), key=lambda k: abs(shares[k][1]))
        shares[i] = (shares[i][0], shares[i][1] + remainder)
    allocs = [{"engine": e[0], "direction": e[1], "quantity": float(e[2]), "share": str(s)}
              for e, s in shares]
    return status, allocs, detail
