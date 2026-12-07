# FROM THE (HUMAN) AUTHOR

The first model here, `ladder_larger`, is a descendent of some explorations with vision models. Initially a "true" vision model trained to predict win probability from images of chess positions, its accuracy made me want to see how strong it would be in "real" play, so I wired it up as a chess engine that minimized the win probability of the opponent's position. I trained some additional CNNs as more "proper" chess engines: on FEN strings rather than board images, focused on puzzle/play strength. Ran some experiments/diagnostics, and decided to move on to transformers.

I wanted to see how strong small, "searchless" models could be. So I ("I" -- Neon/Opus did most of the heavy lifting) trained several variations on a ~1M parameter model, using DeepMind's 10,000 puzzles as an explicit test set, and an arena with Stockfish and other models as a more general test/ELO estimate. The ELO estimates are only *internally* consistent. 

It turned out 1M parameter transformers can be very strong quite trivially. 

So I kept exploring, and here we are. What started as a one hour machine learning project has become a somewhat more thorough exploration of small chess transformers.

The repo has only a few headline models -- looped transformers, and their similarly-sized unlooped counterparts for comparison. Others were created along the way -- each an experiment in how various approaches impact final capabilities. Since they exist anyway and may be of interest in their own right, it seems natural to include some them and some discussion of them. Thus, you'll see them mentioned throughout the documents, and can find them in the repo -- for the most part, they're *tiny* models, so they're not wasting much space!

# FROM HERE ON OUT, ASSUME THE WRITING IS LLM GENERATED UNLESS EXPLICITLY NOTED BY A MARKDOWN ALERT

> [!NOTE]
> Like this.
>
> Hi -- it's me, Chris, repo owner and human being.
>
> Despite being LLM generated, the following has information you may find useful here. For example: how the models were trained, various intermediary and final statistics, how to use them with your software, etc.
> 
> If you'd rather avoid LLM-written documentation, you've been warned! Unfortunately, you'll either have to figure it out yourself or wait until some day in the future when I feel like writing documentation. Sorry!

------------



