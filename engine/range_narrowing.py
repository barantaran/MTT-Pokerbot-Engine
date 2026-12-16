"""How much of an opponent's range survives their postflop actions.

The equity estimate draws opponent hands from a preflop range (the top X% of
starting hands). Without this module that range never changes after the
flop: a player who bets flop, turn and river is still treated as holding any
of their preflop hands, so a middle pair keeps showing ~50% equity and calls
down. Real players read the betting: every bet, raise and call of a bet is
made more often with hands that connected with the board.

``keep_fraction`` turns the table-visible action history of this hand into
the fraction of each opponent's range that is still plausible. The equity
estimator (``engine.pokerstove_equity``) then keeps that top fraction of the
range ranked by strength on the current board, draws included.

Only table-visible events are read: actions and their amounts, never hole
cards.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple

POSTFLOP_STREETS = ("flop", "turn", "river")


@dataclass(frozen=True)
class NarrowingConfig:
    """Share of a range kept after one postflop action.

    Bet sizes are fractions of the pot the bettor faced. Defaults are a
    first estimate of how a competent player's betting range shrinks; they
    are parameters to measure, not tuned constants.
    """

    call_bet: float = 0.70
    small_bet: float = 0.70  # up to small_bet_max of pot
    medium_bet: float = 0.55  # up to medium_bet_max of pot
    large_bet: float = 0.45
    raise_bet: float = 0.35  # a raise over someone else's bet
    small_bet_max: float = 0.40
    medium_bet_max: float = 0.80
    floor: float = 0.08
    # How opponents' shares are used: "each" gives every opponent its own
    # range; "min"/"mean" collapse them into one shared range.
    multiway: str = "each"
    # When to narrow: "facing_bet" (only call/fold/raise decisions against a
    # bet) or "always". The bot's betting thresholds were set against the
    # unnarrowed range: narrowing its own bets too made it stop value betting
    # against callers and lost to "facing_bet" on every table of the cash
    # ladder (runs/cash_ladder_v1each_vs_v0). Betting against the range that
    # will call is a separate change.
    apply_when: str = "facing_bet"
    # Read each opponent's own postflop tendencies (``postflop_stats`` in the
    # game state). A player who continues against 90% of bets keeps 90% of
    # their range when they call; one who bets twice as often as a typical
    # player keeps twice the share. Observed rates are blended with the
    # typical player below, weighted by sample size, so a few hands move
    # little: prior_decisions is the sample worth as much as the prior.
    adaptive: bool = True
    prior_decisions: float = 40.0
    typical_bet_rate: float = 0.40
    typical_raise_vs_bet: float = 0.10
    # River bets are polarized: an opponent whose last river action was a bet
    # or raise of size f (pot fraction) gets river_bluff_scale * f / (1 + 2f)
    # of their kept range from the weakest hands (the share that makes a
    # bluff-catcher indifferent against a balanced player). 0 = value only.
    river_bluff_scale: float = 0.0
    # The same for turn bets (by_street only): without it a turn barrel was
    # all strong hands and draws, and the bot folded overpairs that the
    # solver calls 100% (JJ on 8-2-4-3 facing a pot-size turn bet).
    turn_bluff_scale: float = 0.0
    # In a pot re-raised preflop each street's keep is raised to this power
    # (< 1 keeps more). The per-action shares are for a player's whole
    # range; a 3-bettor's is already its top ~10% and the solver bets most
    # of it, so the same cuts left only sets and AA-QQ: in the v24 duel 3-bet
    # pots were 14% of turn decisions facing a bet and 61% of their solver
    # loss (JJ folded on 8-2-4-3). 1.0 = off. A list gives one power per
    # street (flop, turn, river): at 0.5 on every street the v25 duel called
    # 93% of flop bets in 3-bet pots (solver 69%); v24's flop and turn fold
    # rates there already matched the solver's, its river ones did not.
    reraised_keep_power: Any = 1.0
    # Narrow street by street: each street's actions cut the range on the
    # board as it was on that street (a turn bet is ranked on the turn board),
    # instead of all actions at once on the current board. Needs
    # multiway "each". False: the old one-step cut.
    by_street: bool = False
    # Read each street on its own (see street_profile): the sample on one
    # street worth as much as the player's all-street rate. 0: all streets
    # pooled.
    street_prior: float = 0.0
    # Player types besides the typical one (see type_blend): continue rates
    # vs bets and bet rates of stations, nits and maniacs, each with prior
    # weight type_weight. Empty: the typical player only.
    continue_types: Tuple[float, ...] = ()
    bet_types: Tuple[float, ...] = ()
    type_weight: float = 0.0

    def street_powers(self) -> Tuple[float, float, float]:
        power = self.reraised_keep_power
        values = tuple(power) if isinstance(power, (list, tuple)) else (power,) * 3
        if len(values) != 3:
            raise ValueError("postflop_narrowing.reraised_keep_power: one value or three (flop, turn, river)")
        return tuple(min(1.0, max(0.05, float(value))) for value in values)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any] | bool | None) -> "NarrowingConfig | None":
        if raw is None or raw is False:
            return None
        if raw is True:
            return cls()
        values = dict(raw)
        if not values.pop("enabled", True):
            return None
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown postflop_narrowing keys: {sorted(unknown)}")
        if isinstance(values.get("reraised_keep_power"), list):
            values["reraised_keep_power"] = tuple(float(value) for value in values["reraised_keep_power"])
        for key in ("continue_types", "bet_types"):
            if key in values:
                values[key] = tuple(float(rate) for rate in values[key])
        config = cls(**values)
        if config.type_weight * (len(config.continue_types) + 1) >= 1 or config.type_weight * (len(config.bet_types) + 1) >= 1:
            raise ValueError("postflop_narrowing.type_weight leaves no weight for the typical player")
        if config.apply_when not in ("always", "facing_bet"):
            raise ValueError("postflop_narrowing.apply_when must be 'always' or 'facing_bet'")
        if config.multiway not in ("each", "min", "mean"):
            raise ValueError("postflop_narrowing.multiway must be 'each', 'min' or 'mean'")
        return config


def _blend(observed: float, samples: float, prior: float, prior_samples: float) -> float:
    samples = max(0.0, float(samples))
    return (observed * samples + prior * prior_samples) / (samples + prior_samples)


def type_blend(
    observed: float,
    samples: float,
    prior: float,
    prior_samples: float,
    types: Sequence[float] = (),
    type_weight: float = 0.0,
) -> float:
    """``_blend`` against a mixture of player types instead of one typical
    player.

    The typical rate ``prior`` gets weight 1 - type_weight * len(types), each
    rate in ``types`` (a station who continues 95%, a nit who folds most of
    the time) type_weight. Each type's weight is updated by how likely the
    observed counts are under it (binomial), and the estimate is the
    posterior-weighted average of ``_blend`` toward each type. A few hands
    move little, as before; a run no typical player produces (15 calls in a
    row) moves the estimate to the type that explains it, long before
    prior_samples hands. Without types this is ``_blend``.
    """

    samples = max(0.0, float(samples))
    if not types or type_weight <= 0 or samples <= 0:
        return _blend(observed, samples, prior, prior_samples)
    hits = observed * samples
    candidates = [(max(1e-9, 1.0 - type_weight * len(types)), prior)]
    candidates += [(type_weight, float(rate)) for rate in types]
    logs = []
    for weight, rate in candidates:
        rate = min(0.99, max(0.01, rate))
        logs.append(math.log(weight) + hits * math.log(rate) + (samples - hits) * math.log(1.0 - rate))
    top = max(logs)
    posts = [math.exp(value - top) for value in logs]
    total = sum(posts)
    return sum(
        post / total * _blend(observed, samples, rate, prior_samples)
        for post, (_, rate) in zip(posts, candidates)
    )


STREET_RATES = (("bet_rate", "unbet_decisions"), ("continue_vs_bet", "faced_bets"), ("raise_vs_bet", "faced_bets"))


def street_profile(
    profile: Mapping[str, Any] | None, street: str, street_prior: float
) -> Mapping[str, Any] | None:
    """``profile`` (a ``postflop_snapshot``) with each rate moved toward the
    player's rate on ``street``, weighted by the street's sample against
    ``street_prior``. The counts stay the all-street ones: how far the rate
    is trusted over the typical player still depends on the whole sample.
    The profile is returned unchanged without street data or with
    street_prior 0."""

    if not isinstance(profile, Mapping) or street_prior <= 0:
        return profile
    row = (profile.get("by_street") or {}).get(street)
    if not isinstance(row, Mapping):
        return profile
    adjusted = dict(profile)
    for rate_key, count_key in STREET_RATES:
        overall = float(profile.get(rate_key, 0.0) or 0.0)
        if not (profile.get(count_key) or 0):
            continue  # no sample at all: the typical player applies anyway
        adjusted[rate_key] = _blend(
            float(row.get(rate_key, 0.0) or 0.0), row.get(count_key, 0) or 0, overall, street_prior
        )
    return adjusted


def action_keep(
    event: Mapping[str, Any],
    config: NarrowingConfig,
    profile: Mapping[str, Any] | None = None,
) -> float:
    """Range share kept after one postflop action event.

    ``profile`` is the actor's ``postflop_snapshot``; without one (or with
    ``adaptive`` off) the typical-player shares apply.
    """

    action = str(event.get("action") or "")
    call_amount = int(event.get("call_amount", 0) or 0)
    profile = street_profile(profile, str(event.get("street") or ""), config.street_prior)
    adaptive = config.adaptive and isinstance(profile, Mapping)
    prior_n = config.prior_decisions
    if action == "call" and call_amount > 0:
        if not adaptive:
            return config.call_bet
        continues = type_blend(
            float(profile.get("continue_vs_bet", 0.0) or 0.0),
            profile.get("faced_bets", 0) or 0,
            config.call_bet,
            prior_n,
            config.continue_types,
            config.type_weight,
        )
        return max(config.floor, min(1.0, continues))
    if action != "raise":
        return 1.0  # check, or a fold (the player leaves the hand)
    if call_amount > 0:
        base, observed_key, samples_key, typical = (
            config.raise_bet, "raise_vs_bet", "faced_bets", config.typical_raise_vs_bet
        )
    else:
        pot = float(event.get("pot_size", 0) or 0)
        bet = float(event.get("amount", 0) or 0)
        fraction = bet / pot if pot > 0 else 1.0
        if fraction <= config.small_bet_max:
            base = config.small_bet
        elif fraction <= config.medium_bet_max:
            base = config.medium_bet
        else:
            base = config.large_bet
        observed_key, samples_key, typical = "bet_rate", "unbet_decisions", config.typical_bet_rate
    if not adaptive:
        return base
    rate = type_blend(
        float(profile.get(observed_key, 0.0) or 0.0),
        profile.get(samples_key, 0) or 0,
        typical,
        prior_n,
        config.bet_types if observed_key == "bet_rate" else (),
        config.type_weight,
    )
    return max(config.floor, min(1.0, base * rate / typical))


def opponent_keeps(
    events: Iterable[Mapping[str, Any]],
    hero: str,
    config: NarrowingConfig,
    profiles: Mapping[str, Mapping[str, Any]] | None = None,
) -> Dict[str, float]:
    """Each opponent still in the hand -> product of their postflop keeps."""

    return {
        name: streets[0] * streets[1] * streets[2]
        for name, streets in opponent_street_keeps(events, hero, config, profiles).items()
    }


def opponent_street_keeps(
    events: Iterable[Mapping[str, Any]],
    hero: str,
    config: NarrowingConfig,
    profiles: Mapping[str, Mapping[str, Any]] | None = None,
) -> Dict[str, Tuple[float, float, float]]:
    """Each opponent still in the hand -> (flop, turn, river) products of
    their keeps on each street."""

    profiles = profiles or {}
    street_index = {street: index for index, street in enumerate(POSTFLOP_STREETS)}

    keeps: Dict[str, list] = {}
    folded = set()
    preflop_raises = 0
    for event in events:
        kind = event.get("type")
        if kind == "hand_start":
            # The table passes this hand's events only, but be safe if a
            # longer log is passed: start over at each hand.
            keeps, folded, preflop_raises = {}, set(), 0
            for row in event.get("players", []) or []:
                name = str(row.get("name") or "")
                if name and name != hero:
                    keeps[name] = [1.0, 1.0, 1.0]
            continue
        if kind != "action":
            continue
        player = str(event.get("player") or "")
        if event.get("street") == "preflop" and event.get("action") == "raise":
            preflop_raises += 1
        if not player or player == hero:
            continue
        if event.get("action") == "fold":
            folded.add(player)
            continue
        row = keeps.setdefault(player, [1.0, 1.0, 1.0])
        street = str(event.get("street") or "")
        if street in street_index:
            row[street_index[street]] *= action_keep(event, config, profiles.get(player))
    powers = config.street_powers()
    if preflop_raises >= 2 and any(power < 1 for power in powers):
        keeps = {name: [value ** power for value, power in zip(row, powers)] for name, row in keeps.items()}
    return {name: tuple(value) for name, value in keeps.items() if name not in folded}


def opponent_river_bluffs(
    events: Iterable[Mapping[str, Any]],
    hero: str,
    config: NarrowingConfig,
    street: str = "river",
    scale: float | None = None,
) -> Dict[str, float]:
    """Opponent -> bluff share of their range on ``street``, for those whose
    last action there was a bet or raise (see ``river_bluff_scale``)."""

    scale = config.river_bluff_scale if scale is None else scale

    last: Dict[str, Mapping[str, Any]] = {}
    for event in events:
        if event.get("type") == "hand_start":
            last = {}
            continue
        if event.get("type") != "action" or str(event.get("street") or "") != street:
            continue
        player = str(event.get("player") or "")
        if player and player != hero:
            last[player] = event
    shares = {}
    for name, event in last.items():
        if event.get("action") != "raise":
            continue
        call = float(event.get("call_amount", 0) or 0)
        pot = float(event.get("pot_size", 0) or 0) + call  # the pot after calling
        bet = float(event.get("amount", 0) or 0) - call  # amount is the total put in
        size = min(2.0, bet / pot) if pot > 0 and bet > 0 else 1.0
        shares[name] = scale * size / (1.0 + 2.0 * size)
    return shares


def keep_fraction(
    events: Iterable[Mapping[str, Any]] | None,
    hero: str,
    config: NarrowingConfig | None,
    profiles: Mapping[str, Mapping[str, Any]] | None = None,
) -> float:
    """Range share(s) for the equity estimate, rounded to 0.05 so equal spots
    share a cache entry: a sorted tuple, one per opponent, for multiway
    "each"; one float otherwise."""

    if config is None or not events:
        return 1.0
    keeps = list(opponent_keeps(events, hero, config, profiles).values())
    if not keeps:
        return 1.0

    def rounded(value: float) -> float:
        return max(config.floor, round(round(min(1.0, value) / 0.05) * 0.05, 2))

    if config.multiway == "each":
        bluffs = opponent_river_bluffs(events, hero, config) if config.river_bluff_scale > 0 else {}
        if config.by_street:
            turn_bluffs = (
                opponent_river_bluffs(events, hero, config, "turn", config.turn_bluff_scale)
                if config.turn_bluff_scale > 0
                else {}
            )
            entries = []
            for name, streets in opponent_street_keeps(events, hero, config, profiles).items():
                cut = tuple(1.0 if value >= 0.999 else rounded(value) for value in streets)
                bluff = round(bluffs.get(name, 0.0), 2) if cut[2] < 0.999 else 0.0
                turn_bluff = round(turn_bluffs.get(name, 0.0), 2) if cut[1] < 0.999 else 0.0
                entries.append(cut + (bluff,) + ((turn_bluff,) if turn_bluff > 0 else ()))
            return tuple(sorted(entries, key=lambda entry: (entry[0] * entry[1] * entry[2],) + entry))
        shares = opponent_keeps(events, hero, config, profiles)
        entries = []
        for name, value in shares.items():
            bluff = round(bluffs.get(name, 0.0), 2)
            entries.append((rounded(value), bluff) if bluff > 0 and value < 0.999 else rounded(value))
        return tuple(sorted(entries, key=lambda entry: entry if isinstance(entry, tuple) else (entry, 0.0)))
    value = min(keeps) if config.multiway == "min" else sum(keeps) / len(keeps)
    return rounded(value)
