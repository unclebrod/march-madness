"""Type definitions for March Madness module."""

from typing import Literal

type League = Literal["M", "W"]
type EspnLeague = Literal[
    "mens-college-basketball",
    "womens-college-basketball",
]
