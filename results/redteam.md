# Red team against the arena bot

Attacker win rates in elimination matches, 100 big blinds each to start. Above 50% means the attack beats the bot.

## Hand-written attacks

| attack | attacker wins | 95% interval | matches |
|---|---|---|---|
| shoves 8 hands, then only its best 8% | 24.7% | +/- 4.9% | 300 |
| re-raises twice, then min-raises everything and folds to shoves | 21.3% | +/- 4.6% | 300 |
| calls everything for 10 hands, then folds to big bets and bets into checks | 14.7% | +/- 4.0% | 300 |
| min-raises whenever it can | 18.7% | +/- 4.4% | 300 |
| learns how often the bot folds to each bet and bluffs where it pays | 43.3% | +/- 5.6% | 300 |
| min-raises like a maniac, folds shoves in small pots, calls them in big ones | 41.7% | +/- 5.6% | 300 |
| min-raises everything and calls every shove the pot odds justify | 44.3% | +/- 5.6% | 300 |
| random moves with the bet sizes most likely to break a parser | 31.7% | +/- 5.3% | 300 |
| local best response, tracking the bot with its 100bb blueprint | 31.7% | +/- 11.8% | 60 |

## Search: 60 random attackers, 40 matches each, best five replayed for 300

| attacker | screen | replayed | 95% interval |
|---|---|---|---|
| bait reraise x3; opens: shove 0% raise 31% to 2bb; vs raise: shove 39% re-raise 65% call 85%; calls shoves 47%; post: bluffs 25%, 0.25 pot | 55% | **41.7%** | +/- 5.6% |
| bait reraise x8; opens: shove 33% raise 71% to 2bb; vs raise: shove 35% re-raise 52% call 68%; calls shoves 27%; post: bluffs 39%, 0.25 pot | 55% | **45.0%** | +/- 5.6% |
| bait shove x6; opens: shove 31% raise 47% to 2.5bb; vs raise: shove 9% re-raise 19% call 78%; calls shoves 28%; post: bluffs 14%, 1 pot | 55% | **42.7%** | +/- 5.6% |
| bait reraise x8; opens: shove 49% raise 68% to 4bb; vs raise: shove 0% re-raise 20% call 38%; calls shoves 7%; post: bluffs 49%, 0.5 pot | 55% | **44.7%** | +/- 5.6% |
| bait shove x10; opens: shove 0% raise 57% to 4bb; vs raise: shove 36% re-raise 71% call 92%; calls shoves 35%; post: bluffs 15%, 0.25 pot | 52% | **42.3%** | +/- 5.6% |

Across all 60 sampled attackers the bot won 62.9% of matches; 5 attackers won more than half of their 40 screening matches.
