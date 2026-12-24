# Making pikapro match Pokémon Showdown 0.11.11 in Gen 9 OU

The patch applies to the [pikapro 0.3.0 source release](https://pypi.org/project/pikapro/0.3.0/) (MIT, see `LICENSE.pikapro`). `setup.sh` builds and installs it. Recheck it after upgrading either engine.

## What caused the damage differences?

Both discrepancies started with a Speed tie between two Alomomola. During Flip Turn, before requesting the replacement, the reference runs one end-of-action Update and a BeforeSwitchOut event. The Rust port ran an additional Update for the pending switch. This extra event shuffled the two equally fast Pokémon, consuming one extra random draw. All later rolls shifted. Hard switches retain their normal Update.

I traced draws in Rust's BattleRng and Showdown's PRNG. The first difference occurred at the same point in the event sequence in each failing game.

| Team indices | Four-word seed | First extra draw | Original visible symptom | Matched finish |
|---|---|---|---|---|
| 3, 4 | 1, 2, 3, 7 | Turn 51, decision index 67, Flip Turn after Wish | Alomomola had 41 instead of 30 HP after Malignant Chain and poison | Turn 59 |
| 4, 5 | 1, 2, 3, 8 | Turn 43, decision index 51, first of two Flip Turns | Gholdengo had 172 instead of 175 HP following the second Flip Turn | Turn 91 |

The patch also plays the validator's normalized Gen 9 OverUsed team when valid, so Keldeo with Secret Sword appears as Keldeo-Resolute. It emits Supreme Overlord's silent end on switching as the pinned reference does.

## How it was checked

With the patch, 14 complete matches (602 turns) gave the same logs, private request fields and results as Pokémon Showdown 0.11.11. That does not cover every mechanic. The traces are not included here.
