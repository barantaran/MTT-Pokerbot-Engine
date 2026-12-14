# Cash trainer alpha: guide for the evaluator

Thank you for testing. The trainer is a 6-max No-Limit Hold'em cash table, 100bb deep, where
you play against five bots. It is meant for **offline practice only**: it never connects to a poker
site, and it must not be used while you play real-money games.

What we want to learn from you: **do the bots play like real regulars at your stakes, and where don't
they?** Their win rate against you matters less than whether their lines look human and sound.

## Playing

1. Start the table (see "Running it" below) and open http://127.0.0.1:8765.
2. Keys: **F** fold, **C** check/call, **R** type a raise size in big blinds and press **Enter**, **N** next hand.
   The preset buttons size a raise to 2.5x/3x preflop, or 33%/50%/75%/pot postflop.
3. Every hand starts at 100bb, and the button moves one seat a hand. The bots remember how you
   play for the whole session, but only from actions and shown cards, as a player with a HUD would.
4. Please play **at least 500 hands**, ideally in sessions of 200 or more, so the bots have a read
   on you.

## Tagging hands

After a hand, tick tags in the right panel and add a note when something stands out:

| Tag | Use it when |
|---|---|
| `bot-odd` | a bot's line looks unlike a real regular (say which bot and street in the note) |
| `review` | you want to talk about the hand |
| `mistake` | you think you misplayed it |
| `good` | a bot made a play you found strong or realistic |
| `hero-call`, `hero-fold`, `bluff-catch`, `cooler` | spot types, for your own filtering |

You can add your own tags (comma separated). Click a hand in the list to re-read it and tag it later.
"Download filtered" exports only the hands with the tag in the filter box.

## What to send back

The session folder is shown on the page when you end the session (it is under `runs/human/`).
Please send the whole folder; it contains:

- `hands.txt`: your hand histories in PokerStars format (they import into HM3/PT4/GTO Wizard);
- `hands.jsonl`: the same hands with the bots' internal data, for us to replay;
- `tags.jsonl`: your tags and notes.

And a few lines of answers:

1. Preflop: do open, 3-bet and 4-bet ranges and sizes look like your stakes? Too tight or too loose where?
2. Flop and turn: c-bet frequencies and sizes, check-raises, barrels: anything that looks unnatural?
3. River: do the bots bluff, value-bet thin, and call down like regulars? Any obvious exploit?
4. Which bot tendency would you exploit first against a real player pool that played like this?
5. Would you use this to practise? What is missing?

## Running it

```bash
python -m engine.human_table                 # five copies of the current bot
python -m engine.human_table --out runs/human/<folder>   # continue an earlier session
```
