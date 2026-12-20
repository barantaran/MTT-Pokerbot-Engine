from __future__ import annotations

import random

from engine.bot_tools import (
    DecisionContext,
    build_bot_tools,
    derive_itm_distance,
    derive_next_prize_gain_pct,
)
from engine.icm import calculate_exact_icm
from engine.player_interface import Bot
from engine.pokerstove_equity import board_strength, estimate_equity, pot_odds
from engine.board_texture import flop_texture, strong_draw
from engine.postflop_ev import BettingConfig, aggressor_behind, choose_bet
from engine.range_narrowing import NarrowingConfig, keep_fraction, opponent_keeps, opponent_street_keeps


_SPOT_TIGHTNESS = {
    "unknown": 0.00,
    "limped": -0.02,
    "srp": 0.00,
    "single_raised": 0.00,
    "three_bet": 0.06,
    "3bet": 0.06,
    "four_bet": 0.11,
    "4bet": 0.11,
    "five_bet_plus": 0.16,
    "five_bet": 0.16,
    "5bet": 0.16,
    "all_in_pressure": 0.18,
    "allin": 0.18,
}



def _raises_this_street(game_state, street):
    """Bets and raises made so far on ``street`` ("flop", "turn", "river")."""

    return sum(
        1
        for event in game_state.get("_hand_events") or []
        if event.get("type") == "action" and event.get("street") == street and event.get("action") == "raise"
    )

class TournamentEquityBot(Bot):
    """
    Equity bot with explicit MTT risk controls.

    Compared with TightEquityBot, this bot separates call EV from raise pressure,
    tightens marginal calls near payout jumps, and only shoves intentionally when
    the stack is short or the call already commits most of the stack.
    """

    def __init__(
        self,
        *,
        use_preflop_spot_range: bool = True,
        range_profile: str = "legacy",
        range_influence=1.0,
        player_range_sampling: bool = True,
        player_range_sample_config=None,
        raise_sizing: str = "legacy",
        pot_size_buckets=(0.33, 0.50, 0.75, 1.00, 1.25),
        pot_bucket_edge_step: float = 0.05,
        pot_bucket_all_in_spr: float = 1.25,
        tools=None,
        postflop_narrowing=None,
        postflop_betting=None,
        river_call_margin=None,
        turn_call_margin=None,
        flop_call_margin=None,
        flop_raise_threshold_add=None,
        flop_bluff_raise=None,
        range_order="score",
        close_spot_iterations=None,
        call_mix_band=None,
        committed_spr=None,
        river_bluff_catch=None,
        turn_fold_floor=None,
    ):
        super().__init__("TournamentEquityBot")
        # Off by default: None keeps every existing bot's estimates unchanged.
        self.postflop_narrowing = NarrowingConfig.from_mapping(postflop_narrowing)
        self.postflop_betting = BettingConfig.from_mapping(postflop_betting)
        # street -> this session's value bets by menu size and bluff spots:
        # bluffs keep in balance with them (BettingConfig.bluff_equity).
        self._bluff_books = {}
        # River calls need only the price: no later street to realize equity
        # on. None keeps the street/spot margin every existing bot uses.
        self.river_call_margin = None if river_call_margin is None else float(river_call_margin)
        # The same for turn calls. The solver check of v11 (1000 flops) found
        # most facing-bet losses were turn folds with equity at or a little
        # under the price: the turn equity ignores what the call wins on the
        # river. A negative margin calls slightly under the pot odds.
        self.turn_call_margin = None if turn_call_margin is None else float(turn_call_margin)
        # And flop calls: the v15 solver check (626 heads-up flop calls) put
        # the bot's call line about 0.07 over the price (street margin plus
        # spot tightness) where the solver calls half the hands near the
        # price: two streets to come pay for a little missing equity. Each
        # player past the second still adds the multiway margin.
        self.flop_call_margin = None if flop_call_margin is None else float(flop_call_margin)
        # Flop raises against a bet. The v12 solver check (1242 heads-up
        # spots) found the bots raised value hands more often than the solver
        # (25% vs 18% of hands worth a call) and never bluff-raised (solver:
        # 11% of its raises): a raise always meant a strong hand.
        # flop_raise_threshold_add moves the flop raise threshold for value;
        # flop_bluff_raise {"min_equity", "max_equity", "rate"} raises that
        # share of heads-up hands in the equity band (draws, weak pairs)
        # against the first bet of the flop. None: off.
        self.flop_raise_threshold_add = float(flop_raise_threshold_add or 0.0)
        self.flop_bluff_raise = dict(flop_bluff_raise) if flop_bluff_raise else None
        # range_order "strong": narrow (3-bet and tighter) ranges are built in
        # all-in equity order, so AK sits above small pairs; see
        # engine.pokerstove_equity._STRONG_ORDER. "score" is the old order.
        self.range_order = str(range_order or "score")
        # Item 8: when a postflop call is within close_spot_band of its
        # threshold, estimate again with this many Monte Carlo runs (None: off).
        self.close_spot_iterations = None if close_spot_iterations is None else int(close_spot_iterations)
        self.close_spot_band = 0.05
        # Item 5: a postflop call within call_mix_band of its threshold is
        # mixed: called with probability rising from 0 to 1 across the band.
        self.call_mix_band = float(call_mix_band or 0.0)
        # A postflop call that leaves less than committed_spr pots behind gets
        # its (positive) call margin scaled down toward 0: with most of the
        # stack in, the bot calls whenever its equity beats the price.
        self.committed_spr = float(committed_spr or 0.0)
        # Heads-up river call or fold against the first bet of the river.
        # The bettor's range model (top of the range plus a bluff share that
        # makes a bluff-catcher indifferent) gives every hand between their
        # bluffs and their value the same equity, about the price: the v15
        # solver check found 60% of river calls within 0.05 of the price and
        # the solver calling half of them whatever the estimate said. The
        # hand's equity against the bettor's range before the bet ranks
        # bluff-catchers the way the solver does: the call equity is
        # (1 - weight) * equity + weight * (pre-bet equity - margin).
        # None: off.
        self.river_bluff_catch = None
        if river_bluff_catch:
            values = dict(river_bluff_catch)
            unknown = set(values) - {"weight", "margin"}
            if unknown:
                raise ValueError(f"unknown river_bluff_catch keys: {sorted(unknown)}")
            self.river_bluff_catch = {
                "weight": min(1.0, max(0.0, float(values.get("weight", 1.0)))),
                "margin": float(values.get("margin", 0.0)),
            }
        # Heads-up turn, facing the turn's first bet: a hand that beats at
        # least this share of all live combos on the board never folds. The
        # range model sometimes reads an overpair on a dry board far below
        # the price (the opponent's learned bet rates cut their range to
        # monsters); the v24 solver checks (JJ on 8-2-4-3, QQ on 2-2-J-8) had
        # the solver calling every such hand, 0.3-0.4 bb/100 of loss. None: off.
        self.turn_fold_floor = None if turn_fold_floor is None else float(turn_fold_floor)
        self.last_board_keep = 1.0
        self.use_preflop_spot_range = bool(use_preflop_spot_range)
        self.range_profile = str(range_profile or "legacy")
        self.range_influence = range_influence
        self.player_range_sampling = bool(player_range_sampling)
        self.player_range_sample_config = player_range_sample_config
        self.raise_sizing = str(raise_sizing or "legacy")
        self.pot_size_buckets = tuple(float(bucket) for bucket in pot_size_buckets)
        self.pot_bucket_edge_step = max(0.01, float(pot_bucket_edge_step))
        self.pot_bucket_all_in_spr = max(0.0, float(pot_bucket_all_in_spr))
        self.tools = build_bot_tools(tools)

    def get_action(self, game_state):
        hole_cards = game_state.get("hole_cards", [])
        board_cards = game_state.get("board_cards", [])
        pot_size = int(game_state.get("pot_size", 0) or 0)
        stack_size = int(game_state.get("stack_size", 0) or 0)
        call_amount = int(game_state.get("call_amount", 0) or 0)
        min_raise = int(game_state.get("min_raise", 0) or 0)
        active_players = int(game_state.get("active_players", 2) or 2)
        big_blind = int(game_state.get("blinds", {}).get("big", 1) or 1)
        spot_type = str(game_state.get("preflop_spot_type", "unknown") or "unknown").lower()
        position = str(game_state.get("position", "") or "").upper()

        street = len(board_cards)
        stack_bb = stack_size / float(big_blind)
        max_raise_extra = max(0, stack_size - call_amount)
        can_raise = max_raise_extra >= max(1, min_raise)
        required_equity = pot_odds(call_amount, pot_size)

        equity_args = None
        if "hero_equity" in game_state:
            equity = float(game_state["hero_equity"])
        else:
            equity_args = dict(
                hole_cards=hole_cards,
                board_cards=board_cards,
                active_players=active_players,
                opponent_range_pct=game_state.get("opponent_range_pct"),
                preflop_spot_type=spot_type,
                use_preflop_spot_range=self.use_preflop_spot_range,
                table_stats=game_state.get("table_stats"),
                opponent_stats=game_state.get("opponent_stats"),
                opponent_position=game_state.get("opponent_position"),
                opponent_stack_bb=game_state.get("opponent_stack_bb"),
                range_profile=self.range_profile,
                range_order=self.range_order,
                position=position,
                stack_bb=stack_bb,
                players_left=game_state.get("players_left"),
                starting_field=game_state.get("starting_field"),
                paid_places=game_state.get("paid_places"),
                itm_distance=derive_itm_distance(game_state),
                range_influence=self.range_influence,
                player_range_sampling=self.player_range_sampling,
                player_range_sample_config=self.player_range_sample_config,
            )
            equity = estimate_equity(**equity_args, board_keep=self._board_keep(game_state, street))

        payout_pressure = self._payout_pressure(game_state)
        call_margin = self._call_margin(
            street=street,
            active_players=active_players,
            stack_bb=stack_bb,
            game_state=game_state,
            spot_type=spot_type,
            position=position,
        )
        raise_threshold = self._raise_threshold(
            street=street,
            active_players=active_players,
            stack_bb=stack_bb,
            game_state=game_state,
            spot_type=spot_type,
            position=position,
        )
        jam_threshold = self._jam_threshold(
            street=street,
            stack_bb=stack_bb,
            game_state=game_state,
            spot_type=spot_type,
        )
        if street == 3 and call_amount > 0:
            raise_threshold += self.flop_raise_threshold_add
        context = self._apply_tools(
            DecisionContext(
                equity=equity,
                required_equity=required_equity,
                call_margin=call_margin,
                raise_threshold=raise_threshold,
                jam_threshold=jam_threshold,
                street=street,
                active_players=active_players,
                stack_bb=stack_bb,
                spot_type=spot_type,
                position=position,
                call_amount=call_amount,
                stack_size=stack_size,
                min_raise=min_raise,
                big_blind=big_blind,
                payout_pressure=payout_pressure,
                open_size=self._open_size(
                    street=street,
                    big_blind=big_blind,
                    min_raise=min_raise,
                    spot_type=spot_type,
                    position=position,
                ),
                pot_size=pot_size,
                max_raise_extra=max_raise_extra,
            ),
            game_state,
        )
        equity = context.equity
        required_equity = context.required_equity
        call_margin = context.call_margin
        if self.committed_spr > 0 and street >= 3 and call_amount > 0 and call_margin > 0:
            spr_after = max(0, stack_size - call_amount) / max(1, pot_size + call_amount)
            call_margin *= min(1.0, spr_after / self.committed_spr)
        raise_threshold = context.raise_threshold
        jam_threshold = context.jam_threshold

        if context.tool_event is not None:
            game_state["_bot_tool_event"] = dict(context.tool_event)
        if context.tool_events:
            game_state["_bot_tool_events"] = [dict(item) for item in context.tool_events]

        if context.forced_action is not None:
            return context.forced_action

        if can_raise and self._should_jam(
            equity=equity,
            jam_threshold=jam_threshold,
            stack_bb=stack_bb,
            stack_size=stack_size,
            call_amount=call_amount,
        ):
            return ("raise", max_raise_extra)

        if can_raise and self._should_sizing_jam(
            street=street,
            equity=equity,
            jam_threshold=jam_threshold,
            pot_size=pot_size,
            max_raise_extra=max_raise_extra,
        ):
            return ("raise", max_raise_extra)

        if (
            self.postflop_betting is not None
            and equity_args is not None
            and street >= 3
            and call_amount == 0
            and can_raise
        ):
            return self._ev_bet_or_check(game_state, equity_args, pot_size, min_raise, max_raise_extra, street)

        if (
            call_amount > 0
            and street >= 3
            and equity_args is not None
            and self.close_spot_iterations
            and abs(equity - (required_equity + call_margin)) < self.close_spot_band
        ):
            close_args = dict(equity_args, iterations=self.close_spot_iterations)
            equity = estimate_equity(**close_args, board_keep=self._board_keep(game_state, street))

        call_equity = equity
        if (
            self.river_bluff_catch
            and street == 5
            and call_amount > 0
            and active_players == 2
            and equity_args is not None
            and _raises_this_street(game_state, "river") == 1
        ):
            prebet = self._prebet_equity(game_state, equity_args)
            if prebet is not None:
                weight, margin = self.river_bluff_catch["weight"], self.river_bluff_catch["margin"]
                call_equity = (1.0 - weight) * equity + weight * (prebet - margin)
                if equity >= raise_threshold:
                    call_equity = max(call_equity, equity)
                game_state.setdefault("_bot_tool_events", []).append({
                    "tool": "river_bluff_catch",
                    "equity": round(equity, 3),
                    "prebet_equity": round(prebet, 3),
                    "call_equity": round(call_equity, 3),
                    "price": round(required_equity + call_margin, 3),
                })

        # A flush draw or open-ender raises at draw_rate (default: rate) up to
        # the value line: solvers raise draws against a flop bet far more
        # often than weak pairs and air, which keep the plain rate.
        bluff_draw = (
            self.flop_bluff_raise is not None
            and "draw_rate" in self.flop_bluff_raise
            and street == 3
            and strong_draw(hole_cards, board_cards)
        )
        if (
            self.flop_bluff_raise
            and call_amount > 0
            and street == 3
            and can_raise
            and active_players == 2
            and equity < raise_threshold
            and self.flop_bluff_raise["min_equity"] <= equity
            and (bluff_draw or equity < self.flop_bluff_raise["max_equity"])
            and stack_size >= 3 * (pot_size + call_amount)
            and _raises_this_street(game_state, "flop") == 1
        ):
            rng = self._decision_rng(game_state)
            rng.random()  # the first draw is the call mix's; use the next one
            rate = self.flop_bluff_raise["draw_rate"] if bluff_draw else self.flop_bluff_raise["rate"]
            if rng.random() < rate:
                game_state.setdefault("_bot_tool_events", []).append(
                    {"tool": "flop_bluff_raise", "equity": round(equity, 3), "draw": bluff_draw}
                )
                return ("raise", self._raise_size(
                    street=street,
                    pot_size=pot_size,
                    big_blind=big_blind,
                    min_raise=min_raise,
                    max_raise_extra=max_raise_extra,
                    spot_type=spot_type,
                    position=position,
                    equity=raise_threshold,
                    raise_threshold=raise_threshold,
                ))

        threshold = required_equity + call_margin
        if (
            self.turn_fold_floor is not None
            and street == 4
            and call_amount > 0
            and active_players == 2
            and call_equity < threshold + self.call_mix_band
            and _raises_this_street(game_state, "turn") == 1
        ):
            strength = board_strength(hole_cards, board_cards)
            if strength >= self.turn_fold_floor:
                game_state.setdefault("_bot_tool_events", []).append({
                    "tool": "turn_fold_floor",
                    "strength": round(strength, 3),
                    "equity": round(call_equity, 3),
                    "price": round(threshold, 3),
                })
                if not (can_raise and equity >= raise_threshold):
                    return ("call", 0)
        if call_amount > 0 and street >= 3 and self.call_mix_band > 0 and abs(call_equity - threshold) < self.call_mix_band:
            call_share = 0.5 + (call_equity - threshold) / (2.0 * self.call_mix_band)
            if self._decision_rng(game_state).random() >= call_share:
                return ("fold", 0)
            if not (can_raise and equity >= raise_threshold):
                return ("call", 0)
        elif call_amount > 0 and call_equity < threshold:
            return ("fold", 0)

        if can_raise and equity >= raise_threshold:
            return ("raise", self._raise_size(
                street=street,
                pot_size=pot_size,
                big_blind=big_blind,
                min_raise=min_raise,
                max_raise_extra=max_raise_extra,
                spot_type=spot_type,
                position=position,
                equity=equity,
                raise_threshold=raise_threshold,
            ))

        return ("call", 0) if call_amount == 0 or call_equity >= required_equity + call_margin else ("fold", 0)

    def _prebet_equity(self, game_state, equity_args):
        """Equity against the opponents' ranges as they were before this
        river's betting: each street's calls and bets cut on its own board,
        the river left whole and without a bluff share. None without
        narrowing."""

        narrowing = self.postflop_narrowing
        if narrowing is None:
            return None
        streets = opponent_street_keeps(
            game_state.get("_hand_events") or [],
            str(game_state.get("player_id") or ""),
            narrowing,
            game_state.get("postflop_stats") or None,
        )
        if not streets:
            return None

        def share(value):
            return 1.0 if value >= 0.999 else max(narrowing.floor, round(round(min(1.0, value) / 0.05) * 0.05, 2))

        entries = tuple((share(cut[0]), share(cut[1]), 1.0, 0.0) for cut in streets.values())
        args = dict(equity_args)
        if self.close_spot_iterations:
            args["iterations"] = self.close_spot_iterations
        return estimate_equity(**args, board_keep=entries)

    def _call_margin(self, *, street, active_players, stack_bb, game_state, spot_type, position):
        if street == 5 and self.river_call_margin is not None:
            return self.river_call_margin
        if street == 4 and self.turn_call_margin is not None:
            return self.turn_call_margin
        if street == 3 and self.flop_call_margin is not None:
            return self.flop_call_margin + max(0, active_players - 2) * 0.012
        base = {
            0: 0.025,
            3: 0.035,
            4: 0.040,
            5: 0.045,
        }.get(street, 0.04)
        base += max(0, active_players - 2) * 0.012
        base += _SPOT_TIGHTNESS.get(spot_type, 0.0)
        if street == 0:
            base += self._position_call_adjustment(position=position, spot_type=spot_type)
        base += self._payout_pressure(game_state) * 0.10
        if stack_bb <= 10:
            base -= 0.025
        return max(-0.02, min(0.25, base))

    def _raise_threshold(self, *, street, active_players, stack_bb, game_state, spot_type, position):
        base = {
            0: 0.54,
            3: 0.60,
            4: 0.64,
            5: 0.68,
        }.get(street, 0.62)
        base += max(0, active_players - 2) * 0.015
        base += _SPOT_TIGHTNESS.get(spot_type, 0.0)
        if street == 0:
            base += self._position_raise_adjustment(position=position, spot_type=spot_type)
        base += self._payout_pressure(game_state) * 0.08
        if stack_bb <= 14:
            base -= 0.035
        return max(0.36, min(0.90, base))

    def _jam_threshold(self, *, street, stack_bb, game_state, spot_type):
        base = {
            0: 0.58,
            3: 0.64,
            4: 0.68,
            5: 0.72,
        }.get(street, 0.66)
        base += _SPOT_TIGHTNESS.get(spot_type, 0.0)
        base += self._payout_pressure(game_state) * 0.12
        if stack_bb <= 7:
            base -= 0.08
        elif stack_bb <= 12:
            base -= 0.04
        return max(0.45, min(0.94, base))

    def _ev_bet_or_check(self, game_state, equity_args, pot_size, min_raise, max_raise_extra, street=3):
        """Postflop, nothing to call: the bet size (or check) with the best
        one-street EV against each opponent's continuing range."""

        hero = str(game_state.get("player_id") or "")
        profiles = game_state.get("postflop_stats") or {}
        events = game_state.get("_hand_events") or []
        narrowing = self.postflop_narrowing or NarrowingConfig()
        by_street = bool(self.postflop_betting.by_street)
        if by_street:
            streets = opponent_street_keeps(events, hero, narrowing, profiles)
            streets = {name: cut for name, cut in streets.items() if not profiles or name in profiles}
            keeps = {name: cut[0] * cut[1] * cut[2] for name, cut in streets.items()}
        else:
            keeps = opponent_keeps(events, hero, narrowing, profiles)
            keeps = {name: keep for name, keep in keeps.items() if not profiles or name in profiles}
        names = sorted(keeps)  # choose_bet passes shares in this order
        now_index = min(2, max(0, int(street) - 3))

        def share_of(value):
            return max(0.05, round(round(value / 0.05) * 0.05, 2))

        def equity_for(shares):
            if not by_street:
                return estimate_equity(**equity_args, board_keep=tuple(share_of(share) for share in shares))
            # A share below the opponent's current keep is this bet's
            # continue share: it cuts this street's range, on this board.
            entries = []
            for name, share in zip(names, shares):
                cut = list(streets[name])
                if keeps[name] > 0:
                    cut[now_index] *= share / keeps[name]
                entries.append(tuple(1.0 if value >= 0.999 else share_of(value) for value in cut) + (0.0,))
            return estimate_equity(**equity_args, board_keep=tuple(entries))

        choice = choose_bet(
            pot=pot_size,
            max_bet=max_raise_extra,
            min_bet=max(1, min_raise),
            current_keeps=keeps,
            profiles=profiles,
            equity=equity_for,
            config=self.postflop_betting,
            rng=self._decision_rng(game_state),
            leading=aggressor_behind(
                game_state.get("_hand_events") or [],
                hero,
                {3: "flop", 4: "turn", 5: "river"}.get(street, "flop"),
            ),
            cbet_texture=self._cbet_texture(game_state, hero, street),
            street={3: "flop", 4: "turn", 5: "river"}.get(street),
            bluff_book=self._bluff_book(street),
            draw=bool(self.postflop_betting.semi_bluff_draws)
            and strong_draw(game_state.get("hole_cards") or [], game_state.get("board_cards") or []),
        )
        book = self._bluff_books[street]
        if choice.bluff_spot:
            book["spots"] += 1
        elif choice.amount > 0 and choice.equity >= self.postflop_betting.value_equity:
            book["value"][choice.menu] = book["value"].get(choice.menu, 0) + 1
        event = {
            "tool": "postflop_ev",
            "choice": round(choice.size, 2),
            "options": dict(choice.options),
            "equity": round(choice.equity, 3),
        }
        if "_bot_tool_event" not in game_state:
            game_state["_bot_tool_event"] = event
        # Always in the list: the bet-or-check reason is what a hand review needs.
        game_state.setdefault("_bot_tool_events", []).append(dict(event))
        if choice.amount > 0:
            return ("raise", choice.amount)
        return ("call", 0)

    def _bluff_book(self, street):
        """This session's bluff book for a street (3-5), started from the
        configured prior (BettingConfig.bluff_prior)."""

        if street not in self._bluff_books:
            prior = self.postflop_betting.bluff_prior.get({3: "flop", 4: "turn", 5: "river"}.get(street), {})
            self._bluff_books[street] = {"spots": prior.get("spots", 0.0), "value": dict(prior.get("value", {}))}
        return self._bluff_books[street]

    def _cbet_texture(self, game_state, hero, street):
        """The flop's texture when hero made the last preflop raise and may
        c-bet now; None otherwise (or when no texture table is configured)."""

        config = self.postflop_betting
        if street != 3 or config is None or not config.flop_cbet:
            return None
        board = list(game_state.get("board_cards", []) or [])
        if len(board) != 3:
            return None
        raiser, raises = None, 0
        for event in game_state.get("_hand_events") or []:
            if event.get("type") == "hand_start":
                raiser, raises = None, 0
            elif event.get("type") == "action" and event.get("street") == "preflop" and event.get("action") == "raise":
                raiser, raises = str(event.get("player") or ""), raises + 1
        if raiser != hero:
            return None
        return ("3bet:" if raises >= 2 else "") + flop_texture(board)

    def _decision_rng(self, game_state):
        """A random stream for mixing, seeded by this decision's public state
        and hole cards: reproducible, different from hand to hand, and it
        leaves the global stream (other bots' noise) untouched."""

        events = game_state.get("_hand_events") or []
        hand_id = next((event.get("hand_id") for event in events if event.get("hand_id") is not None), None)
        key = repr((
            str(game_state.get("player_id") or ""),
            hand_id,
            len(events),
            tuple(str(card) for card in game_state.get("hole_cards", []) or []),
            tuple(str(card) for card in game_state.get("board_cards", []) or []),
            int(game_state.get("pot_size", 0) or 0),
            int(game_state.get("call_amount", 0) or 0),
        ))
        return random.Random(key)

    def _board_keep(self, game_state, street):
        """Share of the opponent range still plausible after their postflop
        actions in this hand (1.0 preflop or with narrowing off)."""

        keep = 1.0
        narrowing = self.postflop_narrowing
        facing_bet = int(game_state.get("call_amount", 0) or 0) > 0
        if narrowing is not None and street >= 3 and (narrowing.apply_when == "always" or facing_bet):
            keep = keep_fraction(
                game_state.get("_hand_events"),
                str(game_state.get("player_id") or ""),
                self.postflop_narrowing,
                game_state.get("postflop_stats") or None,
            )
        self.last_board_keep = keep
        return keep

    def _should_jam(self, *, equity, jam_threshold, stack_bb, stack_size, call_amount):
        if equity < jam_threshold:
            return False
        if stack_bb <= 10:
            return True
        if stack_size <= 0:
            return False
        committed_fraction = call_amount / float(stack_size)
        return committed_fraction >= 0.70

    def _should_sizing_jam(self, *, street, equity, jam_threshold, pot_size, max_raise_extra):
        if self.raise_sizing not in {"pot_buckets", "postflop_pot_buckets"}:
            return False
        if street == 0 or pot_size <= 0 or max_raise_extra <= 0:
            return False
        if equity < jam_threshold:
            return False
        return max_raise_extra <= pot_size * self.pot_bucket_all_in_spr

    def _raise_size(
        self,
        *,
        street,
        pot_size,
        big_blind,
        min_raise,
        max_raise_extra,
        spot_type,
        position,
        equity=None,
        raise_threshold=None,
    ):
        use_pot_buckets = self.raise_sizing == "pot_buckets" or (
            self.raise_sizing == "postflop_pot_buckets" and street > 0
        )
        if use_pot_buckets:
            target = self._pot_bucket_raise_size(
                pot_size=pot_size,
                big_blind=big_blind,
                min_raise=min_raise,
                equity=equity,
                raise_threshold=raise_threshold,
            )
            return min(max_raise_extra, target)
        if street == 0:
            target = self._open_size(
                street=street,
                big_blind=big_blind,
                min_raise=min_raise,
                spot_type=spot_type,
                position=position,
            )
        else:
            target = max(min_raise, int(max(big_blind, pot_size * 0.60)))
        return min(max_raise_extra, target)

    def _pot_bucket_raise_size(self, *, pot_size, big_blind, min_raise, equity, raise_threshold):
        buckets = self.pot_size_buckets or (0.33, 0.50, 0.75, 1.00, 1.25)
        if raise_threshold is None or equity is None:
            bucket = buckets[0]
        else:
            edge = max(0.0, float(equity) - float(raise_threshold))
            bucket_index = min(len(buckets) - 1, int(edge / self.pot_bucket_edge_step))
            bucket = buckets[bucket_index]
        target = int(max(big_blind, pot_size * float(bucket)))
        return max(int(min_raise or 0), target)

    def _apply_tools(self, context, game_state):
        for tool in self.tools:
            context = tool.apply(context, game_state)
        return context

    def _open_size(self, *, street, big_blind, min_raise, spot_type, position):
        if street != 0:
            return max(0, int(min_raise or 0))
        open_bb = self._preflop_open_bb(position=position, spot_type=spot_type)
        return max(int(min_raise or 0), int(open_bb * big_blind))

    def _position_call_adjustment(self, *, position, spot_type):
        if spot_type in {"three_bet", "3bet", "four_bet", "4bet", "five_bet_plus", "five_bet", "5bet", "all_in_pressure"}:
            return {
                "BTN": -0.010,
                "CO": -0.006,
                "SB": 0.018,
                "BB": -0.018,
            }.get(position, 0.0)
        return {
            "BTN": -0.018,
            "CO": -0.012,
            "HJ": -0.006,
            "SB": 0.014,
            "BB": -0.014,
            "UTG": 0.018,
            "UTG_1": 0.014,
            "UTG_2": 0.010,
        }.get(position, 0.0)

    def _position_raise_adjustment(self, *, position, spot_type):
        if spot_type in {"three_bet", "3bet", "four_bet", "4bet", "five_bet_plus", "five_bet", "5bet", "all_in_pressure"}:
            return {
                "BTN": -0.012,
                "CO": -0.008,
                "SB": 0.018,
                "BB": -0.010,
            }.get(position, 0.0)
        return {
            "BTN": -0.055,
            "CO": -0.040,
            "HJ": -0.022,
            "SB": -0.025,
            "BB": -0.010,
            "UTG": 0.035,
            "UTG_1": 0.025,
            "UTG_2": 0.015,
        }.get(position, 0.0)

    def _preflop_open_bb(self, *, position, spot_type):
        if spot_type not in {"unknown", "limped"}:
            return 3.0
        if position in {"BTN", "CO", "SB"}:
            return 2.2
        if position in {"UTG", "UTG_1", "UTG_2"}:
            return 2.5
        return 2.3

    def _payout_pressure(self, game_state):
        next_prize_gain = max(0.0, derive_next_prize_gain_pct(game_state))
        players_left = int(game_state.get("players_left", 0) or 0)
        paid_places = int(game_state.get("paid_places", 0) or 0)
        if paid_places <= 0 or players_left <= 0:
            return min(1.0, next_prize_gain * 4.0)
        bubble_pressure = 1.0 if paid_places < players_left <= paid_places + 2 else 0.0
        final_table_pressure = 0.5 if players_left <= 10 else 0.0
        return min(1.0, bubble_pressure + final_table_pressure + next_prize_gain * 4.0)


class TournamentEquityBotV2(TournamentEquityBot):
    """
    TournamentEquityBot with one targeted adjustment: tighter preflop reraises.

    The previous version had reasonable VPIP but elevated 3bet frequency. This
    variant leaves calling, opening, postflop play, and jam rules unchanged, and
    only raises the value threshold when reraising over an existing preflop open.
    """

    def __init__(
        self,
        *,
        use_preflop_spot_range: bool = True,
        range_profile: str = "legacy",
        range_influence=1.0,
        player_range_sampling: bool = True,
        player_range_sample_config=None,
        raise_sizing: str = "legacy",
        pot_size_buckets=(0.33, 0.50, 0.75, 1.00, 1.25),
        pot_bucket_edge_step: float = 0.05,
        pot_bucket_all_in_spr: float = 1.25,
        preflop_reraise_tightness: float = 0.08,
        tools=None,
    ):
        super().__init__(
            use_preflop_spot_range=use_preflop_spot_range,
            range_profile=range_profile,
            range_influence=range_influence,
            player_range_sampling=player_range_sampling,
            player_range_sample_config=player_range_sample_config,
            raise_sizing=raise_sizing,
            pot_size_buckets=pot_size_buckets,
            pot_bucket_edge_step=pot_bucket_edge_step,
            pot_bucket_all_in_spr=pot_bucket_all_in_spr,
            tools=tools,
        )
        self.name = "TournamentEquityBotV2"
        self.preflop_reraise_tightness = float(preflop_reraise_tightness)

    def _raise_threshold(self, *, street, active_players, stack_bb, game_state, spot_type, position):
        threshold = super()._raise_threshold(
            street=street,
            active_players=active_players,
            stack_bb=stack_bb,
            game_state=game_state,
            spot_type=spot_type,
            position=position,
        )
        call_amount = int(game_state.get("call_amount", 0) or 0)
        if street == 0 and call_amount > 0 and spot_type in {"srp", "single_raised"}:
            threshold += self.preflop_reraise_tightness
        return max(0.36, min(0.90, threshold))


class TournamentICMEquityBot(TournamentEquityBot):
    """
    TournamentEquityBot with exact ICM pressure when full-table payout state is visible.

    This keeps TournamentEquityBot's call, raise, jam, position, and sizing logic.
    The only behavioral change is replacing heuristic payout pressure with exact
    ICM pressure once the remaining field is represented by the current table.
    """

    def __init__(
        self,
        *,
        use_preflop_spot_range: bool = True,
        range_profile: str = "legacy",
        range_influence=1.0,
        player_range_sampling: bool = True,
        player_range_sample_config=None,
        raise_sizing: str = "legacy",
        pot_size_buckets=(0.33, 0.50, 0.75, 1.00, 1.25),
        pot_bucket_edge_step: float = 0.05,
        pot_bucket_all_in_spr: float = 1.25,
        use_icm: bool = True,
        icm_strength: float = 1.0,
        tools=None,
    ):
        super().__init__(
            use_preflop_spot_range=use_preflop_spot_range,
            range_profile=range_profile,
            range_influence=range_influence,
            player_range_sampling=player_range_sampling,
            player_range_sample_config=player_range_sample_config,
            raise_sizing=raise_sizing,
            pot_size_buckets=pot_size_buckets,
            pot_bucket_edge_step=pot_bucket_edge_step,
            pot_bucket_all_in_spr=pot_bucket_all_in_spr,
            tools=tools,
        )
        self.name = "TournamentICMEquityBot"
        self.use_icm = bool(use_icm)
        self.icm_strength = max(0.0, float(icm_strength))

    def _payout_pressure(self, game_state):
        if not self.use_icm or self.icm_strength <= 0:
            return super()._payout_pressure(game_state)

        exact_pressure = self._exact_icm_pressure(game_state)
        if exact_pressure is not None:
            return min(1.0, exact_pressure * self.icm_strength)
        return min(1.0, self._fallback_icm_pressure(game_state) * self.icm_strength)

    def _exact_icm_pressure(self, game_state):
        table_stacks = game_state.get("table_stacks")
        payouts = game_state.get("payouts")
        hero_index = game_state.get("hero_table_index")
        players_left = int(game_state.get("players_left", 0) or 0)
        if not isinstance(table_stacks, list) or not table_stacks:
            return None
        if players_left != len(table_stacks):
            return None
        if hero_index is None:
            return None

        try:
            hero_index = int(hero_index)
            stacks = [float(stack) for stack in table_stacks]
            payout_values = self._payout_values(payouts)
            hero_stack = max(0.0, float(game_state.get("stack_size", 0) or 0.0))
        except (TypeError, ValueError):
            return None
        if hero_index < 0 or hero_index >= len(stacks) or hero_stack <= 0 or not payout_values:
            return None

        total_chips = sum(stacks)
        if total_chips <= 0:
            return None

        try:
            current_icm = calculate_exact_icm(stacks, payout_values)[hero_index]
            loss_stacks = list(stacks)
            loss_stacks[hero_index] = 0.0
            loss_icm = calculate_exact_icm(loss_stacks, payout_values)[hero_index]
            gain_stacks = list(stacks)
            gain_stacks[hero_index] += min(hero_stack, max(1.0, total_chips * 0.05))
            gain_icm = calculate_exact_icm(gain_stacks, payout_values)[hero_index]
        except ValueError:
            return None

        downside = max(0.0, current_icm - loss_icm)
        upside = max(0.0, gain_icm - current_icm)
        if downside <= 0:
            return 0.0

        bubble_bonus = super()._payout_pressure(game_state) * 0.30
        asymmetry = downside / max(downside + upside, 1e-9)
        return max(0.0, min(1.0, (asymmetry - 0.50) * 1.45 + bubble_bonus))

    def _payout_values(self, payouts):
        if isinstance(payouts, dict):
            return [float(value) for _place, value in sorted(payouts.items(), key=lambda item: int(item[0]))]
        if isinstance(payouts, list):
            return [float(value) for value in payouts]
        return []

    def _fallback_icm_pressure(self, game_state):
        heuristic = super()._payout_pressure(game_state)
        itm_distance = max(0.0, min(1.0, derive_itm_distance(game_state)))
        players_left = int(game_state.get("players_left", 0) or 0)
        paid_places = int(game_state.get("paid_places", 0) or 0)

        pressure = heuristic
        if paid_places > 0 and players_left > paid_places:
            pressure += max(0.0, 1.0 - itm_distance) * 0.20
        return max(0.0, min(1.0, pressure))


class AdaptiveTournamentICMEquityBot(TournamentICMEquityBot):
    """
    ICM tournament bot that adjusts modestly to public table behavior.

    The bot uses aggregate table stats only. Low-sample tables behave like the
    base TournamentICMEquityBot.
    """

    def __init__(
        self,
        *,
        use_preflop_spot_range: bool = True,
        range_profile: str = "legacy",
        range_influence=1.0,
        player_range_sampling: bool = True,
        player_range_sample_config=None,
        raise_sizing: str = "legacy",
        pot_size_buckets=(0.33, 0.50, 0.75, 1.00, 1.25),
        pot_bucket_edge_step: float = 0.05,
        pot_bucket_all_in_spr: float = 1.25,
        use_icm: bool = True,
        icm_strength: float = 1.0,
        tools=None,
    ):
        super().__init__(
            use_preflop_spot_range=use_preflop_spot_range,
            range_profile=range_profile,
            range_influence=range_influence,
            player_range_sampling=player_range_sampling,
            player_range_sample_config=player_range_sample_config,
            raise_sizing=raise_sizing,
            pot_size_buckets=pot_size_buckets,
            pot_bucket_edge_step=pot_bucket_edge_step,
            pot_bucket_all_in_spr=pot_bucket_all_in_spr,
            use_icm=use_icm,
            icm_strength=icm_strength,
            tools=tools,
        )
        self.name = "AdaptiveTournamentICMEquityBot"

    def _call_margin(self, *, street, active_players, stack_bb, game_state, spot_type, position):
        if street == 5 and self.river_call_margin is not None:
            return self.river_call_margin
        if street == 4 and self.turn_call_margin is not None:
            return self.turn_call_margin
        if street == 3 and self.flop_call_margin is not None:
            return self.flop_call_margin + max(0, active_players - 2) * 0.012
        margin = super()._call_margin(
            street=street,
            active_players=active_players,
            stack_bb=stack_bb,
            game_state=game_state,
            spot_type=spot_type,
            position=position,
        )
        stats = self._table_stats(game_state)
        if not stats:
            return margin

        quality = stats["sample_quality"]
        pressure_spot = spot_type in {"srp", "single_raised", "three_bet", "3bet", "four_bet", "4bet", "all_in_pressure"}
        loose_passive = max(0.0, stats["vpip"] - 0.42) * max(0.0, 0.16 - stats["pfr"])
        aggressive = max(0.0, stats["three_bet_rate"] - 0.20)

        margin -= min(0.010, loose_passive * 0.20) * quality
        if pressure_spot:
            margin += min(0.020, aggressive * 0.20) * quality
        if street == 0 and position in {"BTN", "CO", "BB"} and stats["vpip"] >= 0.44 and stats["pfr"] <= 0.14:
            margin -= 0.004 * quality
        return max(-0.02, min(0.25, margin))

    def _raise_threshold(self, *, street, active_players, stack_bb, game_state, spot_type, position):
        threshold = super()._raise_threshold(
            street=street,
            active_players=active_players,
            stack_bb=stack_bb,
            game_state=game_state,
            spot_type=spot_type,
            position=position,
        )
        stats = self._table_stats(game_state)
        if not stats:
            return threshold

        quality = stats["sample_quality"]
        call_amount = int(game_state.get("call_amount", 0) or 0)
        raised_preflop = street == 0 and call_amount > 0
        loose_passive = stats["vpip"] >= 0.44 and stats["pfr"] <= 0.14
        aggressive = stats["three_bet_rate"] >= 0.22 or stats["pfr"] >= 0.32

        if loose_passive:
            threshold -= 0.010 * quality
        if raised_preflop and aggressive:
            threshold += 0.030 * quality
        return max(0.36, min(0.90, threshold))

    def _table_stats(self, game_state):
        stats = game_state.get("table_stats")
        if not isinstance(stats, dict):
            return None
        try:
            quality = max(0.0, min(1.0, float(stats.get("sample_quality", 0.0) or 0.0)))
            if quality < 0.50:
                return None
            return {
                "sample_quality": quality,
                "vpip": max(0.0, min(1.0, float(stats.get("vpip", 0.0) or 0.0))),
                "pfr": max(0.0, min(1.0, float(stats.get("pfr", 0.0) or 0.0))),
                "three_bet_rate": max(0.0, min(1.0, float(stats.get("three_bet_rate", 0.0) or 0.0))),
            }
        except (TypeError, ValueError):
            return None


class ConfiguredTournamentEquityBot(TournamentEquityBot):
    """
    Tournament equity shell assembled from explicit decision tools.

    This class keeps the base equity, position, sizing, and jam mechanics, but
    turns tournament pressure and table exploits into a configurable tool stack.
    It intentionally does not load a hidden default tool set; callers must pass
    every enabled tool explicitly.
    """

    DEFAULT_TOOLS = (
        {"type": "icm_pressure", "priority": 20, "strength": 1.0, "exact_when_available": True},
        {"type": "preflop_reraise_tightness", "priority": 30, "tightness": 0.08},
        {"type": "table_adaptation", "priority": 35, "sample_quality_min": 0.50},
        {
            "type": "button_steal",
            "priority": 40,
            "sample_quality_min": 0.50,
            "max_vpip": 0.30,
            "max_pfr": 0.16,
            "max_three_bet_rate": 0.08,
            "base_discount": 0.018,
            "tightness_multiplier": 0.12,
            "max_discount": 0.040,
            "requires_table_sample": True,
        },
    )

    def __init__(
        self,
        *,
        use_preflop_spot_range: bool = True,
        range_profile: str = "legacy",
        range_influence=1.0,
        player_range_sampling: bool = True,
        player_range_sample_config=None,
        raise_sizing: str = "legacy",
        pot_size_buckets=(0.33, 0.50, 0.75, 1.00, 1.25),
        pot_bucket_edge_step: float = 0.05,
        pot_bucket_all_in_spr: float = 1.25,
        tools=None,
        postflop_narrowing=None,
        postflop_betting=None,
        river_call_margin=None,
        turn_call_margin=None,
        flop_call_margin=None,
        flop_raise_threshold_add=None,
        flop_bluff_raise=None,
        range_order="score",
        close_spot_iterations=None,
        call_mix_band=None,
        committed_spr=None,
        river_bluff_catch=None,
        turn_fold_floor=None,
    ):
        super().__init__(
            use_preflop_spot_range=use_preflop_spot_range,
            range_profile=range_profile,
            range_influence=range_influence,
            player_range_sampling=player_range_sampling,
            player_range_sample_config=player_range_sample_config,
            raise_sizing=raise_sizing,
            pot_size_buckets=pot_size_buckets,
            pot_bucket_edge_step=pot_bucket_edge_step,
            pot_bucket_all_in_spr=pot_bucket_all_in_spr,
            tools=[] if tools is None else tools,
            postflop_narrowing=postflop_narrowing,
            postflop_betting=postflop_betting,
            river_call_margin=river_call_margin,
            turn_call_margin=turn_call_margin,
            flop_call_margin=flop_call_margin,
            flop_raise_threshold_add=flop_raise_threshold_add,
            flop_bluff_raise=flop_bluff_raise,
            range_order=range_order,
            close_spot_iterations=close_spot_iterations,
            call_mix_band=call_mix_band,
            committed_spr=committed_spr,
            river_bluff_catch=river_bluff_catch,
            turn_fold_floor=turn_fold_floor,
        )
        self.name = "ConfiguredTournamentEquityBot"

    def _payout_pressure(self, game_state):
        return 0.0


class ButtonStealTournamentICMEquityBot(TournamentICMEquityBot):
    """
    ICM tournament bot with one exploit: wider unopened button steals.

    This variant keeps the base ICM discipline everywhere else. Its default
    tool stack lowers the preflop raise threshold only when the pot is unopened,
    hero is on the button, the table is tight/passive enough to imply blind
    overfolding, and the open size risks only a small share of the stack.
    """

    DEFAULT_TOOLS = (
        {
            "type": "button_steal",
            "priority": 40,
            "sample_quality_min": 0.50,
            "max_vpip": 0.30,
            "max_pfr": 0.16,
            "max_three_bet_rate": 0.08,
            "base_discount": 0.018,
            "tightness_multiplier": 0.12,
            "max_discount": 0.040,
            "requires_table_sample": True,
        },
    )

    def __init__(
        self,
        *,
        use_preflop_spot_range: bool = True,
        range_profile: str = "legacy",
        range_influence=1.0,
        player_range_sampling: bool = True,
        player_range_sample_config=None,
        raise_sizing: str = "legacy",
        pot_size_buckets=(0.33, 0.50, 0.75, 1.00, 1.25),
        pot_bucket_edge_step: float = 0.05,
        pot_bucket_all_in_spr: float = 1.25,
        use_icm: bool = True,
        icm_strength: float = 1.0,
        tools=None,
    ):
        super().__init__(
            use_preflop_spot_range=use_preflop_spot_range,
            range_profile=range_profile,
            range_influence=range_influence,
            player_range_sampling=player_range_sampling,
            player_range_sample_config=player_range_sample_config,
            raise_sizing=raise_sizing,
            pot_size_buckets=pot_size_buckets,
            pot_bucket_edge_step=pot_bucket_edge_step,
            pot_bucket_all_in_spr=pot_bucket_all_in_spr,
            use_icm=use_icm,
            icm_strength=icm_strength,
            tools=self.DEFAULT_TOOLS if tools is None else tools,
        )
        self.name = "ButtonStealTournamentICMEquityBot"
