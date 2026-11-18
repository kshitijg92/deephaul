"""Settle a single sale against the supplied market counters."""
from deephaul.core.constants import ORE_GLYPHS, unit_price
from deephaul.core.types import SaleLine


def sell(prices: tuple[int, ...], counts: tuple[int, ...],
         sold: tuple[int, ...]) -> tuple[int, tuple[int, ...], list[SaleLine]]:
    lines = []
    for glyph, price, count, prior in zip(ORE_GLYPHS, prices, counts, sold, strict=True):
        if count:
            units = [unit_price(price, prior+i) for i in range(count)]
            lines.append(SaleLine(ore=glyph, units=count, unit_prices=units, credits=sum(units)))
    return sum(line["credits"] for line in lines), tuple(a+b for a,b in zip(sold,counts)), lines
