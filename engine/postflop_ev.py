"""Bet or check by expected value, in a postflop pot no one has bet yet.

For each bet size the model asks how much of each opponent's range would
continue (from that opponent's observed continue rate against bets, adjusted
for size), and what hero's equity is against those continuing ranges:

    EV(bet s)  = P(all fold) * pot
               + P(someone continues) * (equity_vs_continuing * (pot + s + callers * s) - s)
    EV(check)  = equity_vs_current_ranges * pot * check_realization

A thin value bet then pays when worse hands call, and a bluff when enough of
the range folds; against a player who never folds the bluffs disappear on
their own. The model is one street deep: it ignores raises over the bet and
later streets, so ``min_edge_pot`` asks a bet to beat checking by a margin.

Only table-visible inputs: the action history, opponents' public postflop
stats, hero's own cards.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence, Tuple

POSTFLOP_STREETS = ("flop", "turn", "river")


@dataclass(frozen=True)
class BettingConfig:
    sizes: Tuple[float, ...] = (0.33, 0.66, 1.0)  # fractions of the pot
    typical_continue: float = 0.58  # share of a range that continues vs a ~2/3-pot bet
    reference_size: float = 0.66  # the size typical_continue and observed rates refer to
    prior_decisions: float = 40.0  # sample worth as much as the typical player
    check_realization: float = 0.95  # share of equity a check realizes
    min_edge_pot: float = 0.03  # a bet must beat checking by this share of the pot
    min_continue: float = 0.05
    # Leading into the last street's aggressor, who is still to act behind:
    # solvers check nearly every hand there (the aggressor bets for them), so
    # only a near-nut hand may lead. 1.0 never leads.
    lead_min_equity: float = 0.85
    # Pot-sized bets (this pot fraction and up) are kept for value: a hand
    # with less equity than big_size_min_equity against the current ranges
    # does not consider them, unless every opponent is a known station who
    # continues against that size at least big_size_station_continue.
    big_size: float = 0.9
    big_size_min_equity: float = 0.70
    big_size_station_continue: float = 0.85
    # Sizes by street, replacing ``sizes`` there (flop c-bets keep flop_cbet):
    # {"turn": [...], "river": [...]}, e.g. to add overbets late. Empty: sizes.
    street_sizes: Mapping[str, Tuple[float, ...]] = field(default_factory=dict)
    # Bets above the pot (overbets) are polar: a hand that is not bluffing
    # needs at least this equity against the current ranges to consider one.
    # None: big_size_min_equity, as for pot-sized bets.
    overbet_min_equity: Optional[float] = None
    # Bluffs: hands with less equity than bluff_equity (0 = off) do not pick
    # their own size. Picked per hand, every bluff goes to the biggest size
    # it may use (the most folds), so each size says whether the bet is a
    # bluff: value-only pot bets, bluff-heavy 2/3 bets. Instead a balanced
    # range puts size / (1 + size) bluffs behind each value bet of a size,
    # and choose_bet's bluff_book counts hero's value bets by size (equity
    # at least value_equity) and the spots where a bluff beat checking.
    # Such a spot bluffs with probability budget / spots (at most 1), the
    # budget being the sum of value bets times size / (1 + size), at a size
    # drawn with weight (value bets there + 1) * size / (1 + size). Bluffs
    # may use the big sizes too, as a solver's big bets are polarized (nuts
    # and bluffs); medium hands still may not. The solver check of v15 had
    # the bot bluffing the river about twice as often as the solver.
    # bluff_prior: the book each street starts a session with, {street:
    # {"spots": n, "value": {size: n}}}: a seat sees few river bluff spots
    # in a session, so its own counts take over only slowly.
    # semi_bluff_draws: on the flop and turn a strong draw (choose_bet's
    # draw) bluffs the same way unless it is already a value hand: equity
    # cannot tell a draw from a weak pair, and without draws the flop's
    # overbets were ~95% strong hands.
    bluff_equity: float = 0.0
    value_equity: float = 0.5
    semi_bluff_draws: bool = False
    # Those draws bet only sizes of at least this pot fraction when the menu
    # has one: solvers bet draws big, and the flop's small bets are mostly
    # merged range bets. 0 = any size.
    semi_bluff_min_size: float = 0.0
    bluff_prior: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # Pure bluffs (equity under bluff_equity, not a draw) by street: their
    # rate times bluff_rate_scale[street], at sizes up to
    # bluff_max_size[street]. The v24 solver check (805 deals) found turn
    # bluffs, all at pot size at a rate near 2/3, cost 80 bb in 89 spots
    # where checking cost 3 and a third-pot bet 6: the solver checks 3/4 of
    # those hands. Empty: no change.
    bluff_rate_scale: Mapping[str, float] = field(default_factory=dict)
    bluff_max_size: Mapping[str, float] = field(default_factory=dict)
    # Mixed strategies: every option (check included) whose EV is within this
    # share of the pot of the best one may be played, weighted by closeness.
    # 0 always plays the best option.
    mix_band_pot: float = 0.0
    # Flop c-bets by board texture (engine.board_texture): texture ->
    # {"sizes": [pot fractions], "check_bonus": share of the pot added to
    # checking's EV}. The preflop raiser, first in or checked to on the flop,
    # bets from that texture's sizes and checks more where solvers do (ace-high
    # and monotone boards). A "3bet:<texture>" key applies in 3-bet pots, a
    # plain one in single-raised pots; a pot type without an entry uses the
    # plain sizes. Empty: the plain sizes everywhere.
    flop_cbet: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    # The check bonus protects a balanced checking range, which only matters
    # against players who play back like a regular. It fades linearly as an
    # opponent's continue rate vs bets (blended with the typical player by
    # sample, as in continue_share) moves away from typical_continue, and is
    # gone at this distance: a station, or a player who folds too much, gets
    # bet into instead, and past half the distance the bot also bets from the
    # texture's sizes plus the plain ones. 0: the full bonus against everyone.
    cbet_bonus_fade: float = 0.0
    # Opponents' continue rates read per street (range_narrowing.street_profile):
    # the sample on one street worth as much as the all-street rate. 0: pooled.
    street_prior: float = 0.0
    # Continue rates of player types besides the typical one, each with prior
    # weight type_weight (range_narrowing.type_blend): the bot treats a
    # player as a station or a folder once the counts say so. Empty: the
    # typical player only.
    continue_types: Tuple[float, ...] = ()
    type_weight: float = 0.0
    # Cut each opponent's range street by street, on each street's own board
    # (as range_narrowing's by_street does for calls), instead of all their
    # keeps at once on the current board. The one-step cut ranks a flop or
    # turn call by river strength, so the draws a player called with drop
    # out and the river range is all made hands: a hand like two pair then
    # reads near zero equity, checks behind as if beaten or bets as a bluff.
    by_street: bool = False

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | bool | None) -> "BettingConfig | None":
        if raw is None or raw is False:
            return None
        if raw is True:
            return cls()
        values = dict(raw)
        if not values.pop("enabled", True):
            return None
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown postflop_betting keys: {sorted(unknown)}")
        if "sizes" in values:
            values["sizes"] = tuple(float(size) for size in values["sizes"])
            if not values["sizes"] or min(values["sizes"]) <= 0:
                raise ValueError("postflop_betting.sizes must be positive pot fractions")
        if "continue_types" in values:
            values["continue_types"] = tuple(float(rate) for rate in values["continue_types"])
            if float(values.get("type_weight", 0.0)) * (len(values["continue_types"]) + 1) >= 1:
                raise ValueError("postflop_betting.type_weight leaves no weight for the typical player")
        if "flop_cbet" in values:
            from engine.board_texture import TEXTURES

            table = {}
            for texture, entry in dict(values["flop_cbet"]).items():
                if texture.removeprefix("3bet:") not in TEXTURES:
                    raise ValueError(f"postflop_betting.flop_cbet: unknown texture {texture!r}")
                entry = dict(entry)
                extra = set(entry) - {"sizes", "check_bonus"}
                if extra:
                    raise ValueError(f"postflop_betting.flop_cbet.{texture}: unknown keys {sorted(extra)}")
                sizes = tuple(float(size) for size in entry.get("sizes", values.get("sizes", cls.sizes)))
                if not sizes or min(sizes) <= 0:
                    raise ValueError(f"postflop_betting.flop_cbet.{texture}.sizes must be positive pot fractions")
                table[texture] = {"sizes": sizes, "check_bonus": float(entry.get("check_bonus", 0.0))}
            values["flop_cbet"] = table
        if "street_sizes" in values:
            table = {}
            for street, sizes in dict(values["street_sizes"]).items():
                sizes = tuple(float(size) for size in sizes)
                if street not in POSTFLOP_STREETS or not sizes or min(sizes) <= 0:
                    raise ValueError("postflop_betting.street_sizes: streets flop/turn/river, positive pot fractions")
                table[street] = sizes
            values["street_sizes"] = table
        for key in ("bluff_rate_scale", "bluff_max_size"):
            if key in values:
                table = {street: float(value) for street, value in dict(values[key]).items()}
                if set(table) - set(POSTFLOP_STREETS) or any(value < 0 for value in table.values()):
                    raise ValueError(f"postflop_betting.{key}: streets flop/turn/river, values >= 0")
                values[key] = table
        if "bluff_prior" in values:
            prior = {}
            for street, entry in dict(values["bluff_prior"]).items():
                if street not in POSTFLOP_STREETS:
                    raise ValueError(f"postflop_betting.bluff_prior: unknown street {street!r}")
                entry = dict(entry)
                extra = set(entry) - {"spots", "value"}
                if extra:
                    raise ValueError(f"postflop_betting.bluff_prior.{street}: unknown keys {sorted(extra)}")
                value = {float(size): float(count) for size, count in dict(entry.get("value", {})).items()}
                spots = float(entry.get("spots", 0))
                if spots < 0 or any(size <= 0 or count < 0 for size, count in value.items()):
                    raise ValueError(f"postflop_betting.bluff_prior.{street}: counts must be >= 0, sizes > 0")
                prior[street] = {"spots": spots, "value": value}
            values["bluff_prior"] = prior
        return cls(**values)


def continue_share(profile: Mapping[str, Any] | None, size: float, config: BettingConfig) -> float:
    """Share of an opponent's current range that continues against a bet of
    ``size`` (pot fraction): their observed continue rate, blended with the
    typical player by sample size. The fold share scales with the price the
    bet offers (size / (1 + size)) relative to the reference size, so bigger
    bets get more folds and a player who never folds still never folds."""

    observed = config.typical_continue
    samples = 0.0
    if isinstance(profile, Mapping):
        observed = float(profile.get("continue_vs_bet", config.typical_continue) or 0.0)
        samples = max(0.0, float(profile.get("faced_bets", 0) or 0))
    prior = config.prior_decisions
    from engine.range_narrowing import type_blend

    blended = type_blend(observed, samples, config.typical_continue, prior, config.continue_types, config.type_weight)
    price = size / (1.0 + size)
    reference_price = config.reference_size / (1.0 + config.reference_size)
    folds = (1.0 - blended) * price / reference_price
    return max(config.min_continue, min(1.0, 1.0 - folds))


def check_bonus_scale(
    names: Sequence[str], profiles: Mapping[str, Mapping[str, Any]], config: BettingConfig
) -> float:
    """Share of the texture check bonus to apply against these opponents: 1.0
    against typical players, less the further the most atypical one's blended
    continue rate is from typical_continue (see ``cbet_bonus_fade``)."""

    if config.cbet_bonus_fade <= 0:
        return 1.0
    reference = continue_share(None, config.reference_size, config)
    gap = max(
        (abs(continue_share(profiles.get(name), config.reference_size, config) - reference) for name in names),
        default=0.0,
    )
    return max(0.0, 1.0 - gap / config.cbet_bonus_fade)


@dataclass
class BetChoice:
    size: float  # pot fraction; 0.0 is a check
    amount: int
    ev: float
    check_ev: float
    options: Dict[str, float] = field(default_factory=dict)
    equity: float = 0.0  # hero's equity against the current ranges
    menu: float = 0.0  # the menu size bet (before the stack cap); 0.0 is a check
    bluff_spot: bool = False  # a bluff beat checking here (bluff_equity)


def aggressor_behind(events: Iterable[Mapping[str, Any]], hero: str, street: str) -> bool:
    """Is the last aggressor of the previous betting round still in the hand
    and yet to act on ``street``? Betting now is then a lead (a donk bet)."""

    order = ("preflop",) + POSTFLOP_STREETS
    if street not in POSTFLOP_STREETS:
        return False
    previous = order[order.index(street) - 1]
    aggressor = None
    folded = set()
    acted_now = set()
    for event in events:
        kind = event.get("type")
        if kind == "hand_start":
            aggressor, folded, acted_now = None, set(), set()
            continue
        if kind != "action":
            continue
        player = str(event.get("player") or "")
        action = event.get("action")
        if action == "fold":
            folded.add(player)
        event_street = str(event.get("street") or "")
        if event_street == previous and action == "raise":
            aggressor = player
        if event_street == street:
            acted_now.add(player)
    return bool(aggressor) and aggressor != hero and aggressor not in folded and aggressor not in acted_now


def choose_bet(
    *,
    pot: int,
    max_bet: int,
    min_bet: int,
    current_keeps: Mapping[str, float],
    profiles: Mapping[str, Mapping[str, Any]],
    equity: Callable[[Tuple[float, ...]], float],
    config: BettingConfig,
    leading: bool = False,
    rng: Optional[random.Random] = None,
    cbet_texture: Optional[str] = None,
    street: Optional[str] = None,
    bluff_book: Optional[Mapping[str, Any]] = None,
    draw: bool = False,
) -> BetChoice:
    """Best of checking and each bet size.

    ``current_keeps``: each live opponent's current range share (1.0 = their
    preflop range). ``equity(keeps)`` estimates hero's equity with one range
    share per opponent. ``leading``: the last street's aggressor is still to
    act behind (see ``aggressor_behind``). ``rng`` draws among near-best
    options when ``config.mix_band_pot`` > 0. ``cbet_texture``: the flop's
    texture when hero is the preflop raiser c-betting the flop (uses
    ``config.flop_cbet``). ``street``: "flop", "turn" or "river", to read
    opponents' rates on this street (``config.street_prior``).
    ``bluff_book``: on this street, hero's value bets so far by menu size
    (``"value"``) and the spots where a bluff beat checking (``"spots"``),
    to bluff in balance with them (``config.bluff_equity``). The caller
    updates it from the choice. ``draw``: hero holds a strong draw
    (``config.semi_bluff_draws``).
    """

    names = sorted(current_keeps)
    if pot <= 0 or not names:
        return BetChoice(0.0, 0, 0.0, 0.0)
    if street and config.street_prior > 0:
        from engine.range_narrowing import street_profile

        profiles = {name: street_profile(profiles.get(name), street, config.street_prior) for name in names}
    now = tuple(current_keeps[name] for name in names)
    equity_now = equity(now)
    sizes = config.street_sizes.get(street, config.sizes) if street else config.sizes
    check_ev = equity_now * pot * config.check_realization
    texture = config.flop_cbet.get(cbet_texture) if cbet_texture else None
    if texture:
        scale = check_bonus_scale(names, profiles, config)
        # Against a clearly atypical player (bonus mostly faded) the texture's
        # narrow menu gives way to the full one: a station pays bigger bets.
        sizes = texture["sizes"] if scale >= 0.5 else tuple(sorted(set(texture["sizes"]) | set(sizes)))
        check_ev += texture["check_bonus"] * scale * pot
    best = BetChoice(0.0, 0, check_ev, check_ev, {"check": round(check_ev, 1)}, equity_now)
    if texture:
        best.options["texture"] = cbet_texture
    if leading and equity_now < config.lead_min_equity:
        best.options["lead"] = "checks to the aggressor"
        return best
    bluffing = config.bluff_equity > 0 and (
        equity_now < config.bluff_equity
        or (draw and config.semi_bluff_draws and equity_now < config.big_size_min_equity)
    )
    seen_amounts = set()
    menu_of = {0: 0.0}
    candidates = [(0.0, 0, check_ev)]
    for size in sizes:
        amount = int(round(pot * size))
        amount = max(min_bet, min(max_bet, amount))
        if amount <= 0 or amount in seen_amounts:
            continue
        actual_size = amount / float(pot)
        continues = [continue_share(profiles.get(name), actual_size, config) for name in names]
        if (
            size >= config.big_size
            and not bluffing
            and equity_now < config.big_size_min_equity
            and min(continues) < config.big_size_station_continue
        ):
            continue
        if (
            size > 1.0 + 1e-9
            and not bluffing
            and config.overbet_min_equity is not None
            and equity_now < config.overbet_min_equity
            and min(continues) < config.big_size_station_continue
        ):
            continue
        seen_amounts.add(amount)
        menu_of[amount] = size
        all_fold = 1.0
        for share in continues:
            all_fold *= 1.0 - share
        someone = 1.0 - all_fold
        callers = sum(continues) / someone if someone > 0 else 0.0
        keeps = tuple(keep * share for keep, share in zip(now, continues))
        eq_called = equity(keeps)
        ev = all_fold * pot + someone * (eq_called * (pot + amount + callers * amount) - amount)
        best.options[f"{actual_size:.2f}"] = round(ev, 1)
        candidates.append((actual_size, amount, ev))
        if ev > best.ev and ev >= check_ev + config.min_edge_pot * pot:
            best.size, best.amount, best.ev = actual_size, amount, ev
    if bluffing and rng is not None and len(candidates) > 1:
        book = bluff_book or {}
        counts = book.get("value") or {}
        bets = [(size, amount, ev, (counts.get(menu_of[amount], 0) + 1) * size / (1.0 + size)) for size, amount, ev in candidates[1:]]
        pure = equity_now < config.bluff_equity
        if not pure and config.semi_bluff_min_size > 0:  # a draw
            big = [bet for bet in bets if menu_of[bet[1]] >= config.semi_bluff_min_size - 1e-9]
            bets = big or bets
        if pure and street in config.bluff_max_size:
            small = [bet for bet in bets if menu_of[bet[1]] <= config.bluff_max_size[street] + 1e-9]
            bets = small or [min(bets, key=lambda bet: bet[0])]
        roll = rng.random() * sum(weight for *_, weight in bets)
        for size, amount, ev, weight in bets:
            roll -= weight
            if roll <= 0:
                break
        if best.amount > 0:  # a bluff beats checking here
            budget = sum(count * menu / (1.0 + menu) for menu, count in counts.items())
            rate = min(1.0, (budget + 1.0) / (book.get("spots", 0) + 1.0))
            if pure and street in config.bluff_rate_scale:
                rate *= config.bluff_rate_scale[street]
            best.bluff_spot = True
            best.options["bluff_rate"] = round(rate, 2)
            if rng.random() < rate:
                best.options["bluff_size"] = round(size, 2)
                best.size, best.amount, best.ev = size, amount, ev
            else:
                best.size, best.amount, best.ev = 0.0, 0, check_ev
        best.menu = menu_of[best.amount]
        return best
    band = config.mix_band_pot * pot
    if band > 0 and rng is not None:
        weights = [(size, amount, ev, 1.0 - (best.ev - ev) / band) for size, amount, ev in candidates]
        weights = [item for item in weights if item[3] > 0]
        total = sum(item[3] for item in weights)
        roll = rng.random() * total
        for size, amount, ev, weight in weights:
            roll -= weight
            if roll <= 0:
                best.options["mixed"] = round(size, 2)
                best.size, best.amount, best.ev = size, amount, ev
                break
    best.menu = menu_of[best.amount]
    return best
