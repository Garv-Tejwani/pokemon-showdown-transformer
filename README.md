# Pokémon Showdown Transformer

A 51-million-parameter transformer that learns competitive Pokémon (Gen 9 OU singles) by imitating human games, with a self-play reinforcement learning trainer to improve on them. It trains on a laptop.

**Status: work in progress.** The full-size model has seen 10 million of a planned 100 million decisions, and self-play has not started on it yet. Trained weights are not included.

## Why this is hard

- **Hidden information.** You see six opposing Pokémon, but not their moves, items or stats.
- **Simultaneous moves.** Both players choose at once, so a predictable player loses.
- **Long games.** What happened on turn 3 can matter on turn 40.

## How it works

```mermaid
flowchart LR
    A[Public replays] --> B[Rebuild what each player knew]
    B --> C[Imitation learning]
    C --> D[Policy network]
    D --> E[Self-play with PPO]
    E --> D
    D --> F[Live player]
```

**Inputs.** Each decision becomes 21 tokens: the field, twelve Pokémon, four moves and the last four turns. They include damage and speed estimates. A Rust extension speeds up the encoding.

**Network** ([`policy.py`](src/showdown_transformer/policy.py), [`history.py`](src/showdown_transformer/history.py)). Nine transformer layers of width 640. After layers 2, 5 and 8, every token can look up any earlier turn of the battle, so the whole game stays visible at little cost. It outputs a move, a win chance over 51 bins, and a prediction of the opponent's next action, which is used only in training.

**Data** ([`replay_stream.py`](src/showdown_transformer/training/replay_stream.py), [`backfill.py`](src/showdown_transformer/training/backfill.py)). A public replay does not show what each player privately knew about their own team. The pipeline fills that in, using facts revealed later in the game first and usage statistics second, then feeds it through the same input code that plays live. Decisions that rest on guesses count for less.

**Self-play** ([`selfplay.py`](src/showdown_transformer/training/selfplay.py), [`pool.py`](src/showdown_transformer/training/pool.py)). Worker processes run many battles at once, and one process answers all of their decisions in GPU batches. Learning uses PPO against the current model, its past versions and the starting model. It currently trains the smaller 17M version of the network.

**Opening lead** ([`lead.py`](src/showdown_transformer/lead.py)). The network values all 36 lead pairings, and the choice comes from solving that small matrix game.

## Results so far

After 10 million decisions, on 22,722 decisions from about 400 games it never trained on:

| | This model (51M) | Earlier model (15M) |
|---|---|---|
| Picks the same move as a player rated 1800+ | 55.6% | 56.6% |
| Predicts the winner | 67.4% | 68.5% |

The earlier model learned from 14 million decisions and may have trained on some of these games, which would flatter it.

In games against other bots, after 7.4 million decisions:

| Opponent | Teams | Score (95% interval) |
|---|---|---|
| Earlier 15M model | mixed, so 50% is even | 42% (37–47) |
| [Foul Play](https://github.com/pmariglia/foul-play), a search bot, at 250 ms | one fixed strong team | 63% (51–74), 62 games |

So it does not beat the earlier model yet. The Foul Play score depends partly on the team.

## What I learned

**The win prediction was memorising games.** About 45 decisions from one game share a single answer, won or lost. The model learned to recognise games: its log loss was 0.47 on games it had just trained on and 0.80 on unseen ones, worse than the 0.69 of a coin flip. Learning the winner from one decision in eight, and mixing four times as many games together, fixed that. The loss on unseen games has since fallen to about 0.60.

**Memory grew to 25 GB on the Mac's GPU.** Every batch had a new shape, and one very long battle made the whole batch reserve room for its turns. Rounding sizes and handling long battles separately holds it at about 7 GB, with identical outputs.

**Tests that mattered most:** cutting off a game's future must not change any earlier input, and a paused run must continue with exactly the next batch.

## Try it

Needs macOS or Linux, [uv](https://docs.astral.sh/uv/), Rust 1.88 or newer, `curl` and `patch`. I have only tested it on an Apple Silicon Mac.

```bash
./setup.sh                    # installs everything, builds the engine and encoder, runs the tests
source .venv/bin/activate
```

Train on human games. The download is 5.7 GB:

```bash
python -m showdown_transformer.training.fetch data/metamon
python -m showdown_transformer.training.build_games data/games data/metamon/*.parquet
python -m showdown_transformer.training.imitate train runs/first data/games
python -m showdown_transformer.training.dashboard runs/first      # writes runs/first/progress.html
```

Create a file called `STOP` in the run folder to pause. Run the same command again, without that file, to continue.

`selfplay` needs an existing checkpoint of the 17M version to start from, which is not included.

## Layout

| Folder | Contents |
|---|---|
| `src/showdown_transformer/` | Inputs, network, lead choice and live player |
| `src/showdown_transformer/tracker/` | Battle engine wrapper and replay reading |
| `src/showdown_transformer/training/` | Data, imitation, self-play and progress page |
| `native/` | Rust encoder and matrix-game solver |
| `engine_patch/` | A small patch that makes the battle engine match Pokémon Showdown |
| `teams/` | Three example teams |

## Limits

- About a third of training decisions have a fully known set of moves. The rest include guesses.
- The live player has no network client. It turns server messages into commands and leaves the connection to you.
- Bot play on the public server has its own rules. Check Pokémon Showdown's bot policy first.

## Credits

- Replays: [Metamon](https://huggingface.co/datasets/jakegrigsby/metamon-raw-replays) by Jake Grigsby. They are downloaded, not redistributed here.
- Battle engine: [pikapro](https://pypi.org/project/pikapro/) (MIT), with the patch in `engine_patch/`.
- Battle parsing: [poke-env](https://github.com/hsahovic/poke-env). Game data: [Pokémon Showdown](https://github.com/smogon/pokemon-showdown).
- Usage statistics: [Smogon](https://www.smogon.com/stats/), collected in `data/sets_2026_gen9ou.json`.

Developed with the help of AI coding tools. This is an unofficial fan project, not affiliated with Nintendo, Game Freak or The Pokémon Company.
