# Red team against the arena bot

Attacker win rates in elimination matches, 100 big blinds each to start. Above 50% means the attack beats the bot.

## Hand-written attacks

| attack | attacker wins | 95% interval | matches |
|---|---|---|---|
| shoves 8 hands, then only its best 8% | 26.3% | +/- 5.0% | 300 |
| re-raises twice, then min-raises everything and folds to shoves | 21.3% | +/- 4.6% | 300 |
| calls everything for 10 hands, then folds to big bets and bets into checks | 16.3% | +/- 4.2% | 300 |
| min-raises whenever it can | 20.3% | +/- 4.6% | 300 |
| local best response, tracking the bot with its 100bb blueprint | 33.3% | +/- 11.9% | 60 |

## Search: 60 random attackers, 40 matches each, best five replayed for 300

| attacker | screen | replayed | 95% interval |
|---|---|---|---|
| opens: shove 0% raise 31% to 3bb; vs raise: shove 13% re-raise 57% call 80%; calls shoves 58%; post: bluffs 42%, 0.75 pot | 68% | **44.0%** | +/- 5.6% |
| opens: shove 6% raise 82% to 2.5bb; vs raise: shove 0% re-raise 58% call 94%; calls shoves 44%; post: bluffs 24%, 1 pot | 60% | **44.3%** | +/- 5.6% |
| bait shove x9; opens: shove 1% raise 7% to 2bb; vs raise: shove 0% re-raise 28% call 87%; calls shoves 28%; post: bluffs 1%, 0.5 pot | 57% | **44.0%** | +/- 5.6% |
| opens: shove 0% raise 7% to 3bb; vs raise: shove 0% re-raise 29% call 43%; calls shoves 27%; post: bluffs 44%, 0.25 pot | 55% | **45.7%** | +/- 5.6% |
| opens: shove 0% raise 5% to 2.5bb; vs raise: shove 2% re-raise 41% call 63%; calls shoves 18%; post: bluffs 30%, 0.25 pot | 55% | **38.7%** | +/- 5.5% |

Across all 60 sampled attackers the bot won 62.6% of matches; 8 attackers won more than half of their 40 screening matches.
