# LinkedIn Post: Chess ML Build Update

I have been building a neural network that plays 1+1 bullet chess.

The first version is now trained and running locally.

It is a 2.0M-parameter policy + value CNN trained on 5 million positions from 2400+ Lichess bullet games. After two epochs, it reaches 48.2% exact move agreement on a held-out set of 100,000 positions, while making a move locally in about 5 ms.

The interesting part is what that number does and does not mean.

The model has picked up recognisable opening preferences: it plays 1.e4 36% of the time, responds to 1.e4 with the Sicilian 28% of the time, and now finds the simple tactical positions I have tested it on.

But copying strong human moves is not the same as knowing how to win. Against stronger engines, the raw network still makes tactical mistakes. Adding a shallow alpha-beta search made a real difference: at a 600 ms/move budget, search scored 94% against the raw policy in a small colour-reversed match set (+8 =1 -0).

That is the current lesson from the project: learned intuition gets you candidate moves; search is what turns that intuition into calculation.

Next I am working on an opening book, more training data, and self-play fine-tuning on positions the model actually reaches.

I am building this to be a bot I can play against through the sanctioned Lichess Bot API. Happy to share more of the technical details if there is interest.

#MachineLearning #Chess #DeepLearning #Python #ArtificialIntelligence #BuildInPublic

## Attach in this order

1. `01-training-results.png` — training curve and core metrics.
2. `02-move-selection.png` — opening preferences and search result.
