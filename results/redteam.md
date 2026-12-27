# Red team against the arena bot

Attacker win rates in elimination matches, 100 big blinds each to start. Above 50% means the attack beats the bot.

## Hand-written attacks

| attack | attacker wins | 95% interval | matches |
|---|---|---|---|
| shoves 8 hands, then only its best 8% | 25.3% | +/- 4.9% | 300 |
| re-raises twice, then min-raises everything and folds to shoves | 21.3% | +/- 4.6% | 300 |
| calls everything for 10 hands, then folds to big bets and bets into checks | 14.7% | +/- 4.0% | 300 |
| min-raises whenever it can | 16.3% | +/- 4.2% | 300 |
| learns how often the bot folds to each bet and bluffs where it pays | 44.0% | +/- 5.6% | 300 |
| min-raises like a maniac, folds shoves in small pots, calls them in big ones | 42.7% | +/- 5.6% | 300 |
| min-raises everything and calls every shove the pot odds justify | 44.7% | +/- 5.6% | 300 |
| random moves with the bet sizes most likely to break a parser | 35.0% | +/- 5.4% | 300 |
| local best response, tracking the bot with its 100bb blueprint | 18.3% | +/- 9.8% | 60 |

## Search: 60 random attackers, 40 matches each, best five replayed for 300

| attacker | screen | replayed | 95% interval |
|---|---|---|---|
| opens: shove 0% raise 45% to 2bb; vs raise: shove 3% re-raise 6% call 35%; calls shoves 20%; post: bluffs 27%, 1 pot | 62% | **40.3%** | +/- 5.6% |
| bait call x2; opens: shove 0% raise 5% to 4bb; vs raise: shove 38% re-raise 63% call 83%; calls shoves 44%; post: bluffs 44%, 1.5 pot | 60% | **36.3%** | +/- 5.4% |
| opens: shove 37% raise 63% to 4bb; vs raise: shove 0% re-raise 60% call 91%; calls shoves 57%; post: bluffs 7%, 0.5 pot | 57% | **45.7%** | +/- 5.6% |
| bait shove x1; opens: shove 0% raise 87% to 3bb; vs raise: shove 0% re-raise 47% call 71%; calls shoves 21%; post: bluffs 24%, 1.5 pot | 57% | **47.0%** | +/- 5.6% |
| opens: shove 16% raise 95% to 4bb; vs raise: shove 30% re-raise 62% call 76%; calls shoves 10%; post: bluffs 45%, 0.75 pot | 57% | **47.3%** | +/- 5.6% |

Across all 60 sampled attackers the bot won 62.0% of matches; 10 attackers won more than half of their 40 screening matches.
