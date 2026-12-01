I've been spending a lot of time this month thinking about NaNoGenMo in the age of LLMs.

NaNoGenMo long predates these Transformer-based neural networks, of course. In hindsight my sense is that there was a definite change in the atmosphere around 2019, when the "too dangerous to release" GPT-2 was announced. The short context length and difficulty of working with the early base models meant that generating a novel was still a chore, but they would happily spill reams of semi-coherent text that looks an awful lot like novel-like prose.

Who knew that Orwell's most accurate prediction, in a novel that is not really concerned with predicting the future, would be Julia, the mechanic working on novel-writing machines?

> [...] she worked, as he had guessed, on the novel-writing machines in the Fiction Department. She enjoyed her work, which consisted chiefly in running and servicing a powerful but tricky electric motor. She was ‘not clever’, but was fond of using her hands and felt at home with machinery. She could describe the whole process of composing a novel, from the general directive issued by the Planning Committee down to the final touching-up by the Rewrite Squad. But she was not interested in the finished product. She ‘didn’t much care for reading,’ she said. Books were just a commodity that had to be produced, like jam or bootlaces.

Well, despite Kindle Unlimited's attempts to embrace the production of books as a kind of extruded jam, and the publishing industry's keen interest in turning their editing department into bootlaces, we might still be able to find some artstic merit left in the world.

NaNoGenMo has never been about the mere act of producing text, after all. In my gauzy memories of the those halcyon dayswe got fifty thousand meows worked out of our system pretty early and got down to the business of trying to generate something interesting. Coherent text is a easy enough. You can do it with all kinds of techniques: Markov chains, templated grammars, planners, even neural networks. What I realized, as the years passed and the NaNoGenMo generators advanced by their dozens and hundreds, was that what I valued in the novels was the concept. There were some attempts to produce readable novels, but the ones I found interesting had a strong idea that was driving through the heart of the text. [The Seeker](https://github.com/dariusk/NaNoGenMo-2014/issues/146) was about the idea it enacted more than it was about any single part of the text. A performance, if you will. [Megawatt](https://github.com/dariusk/NaNoGenMo-2014/issues/132) takes a simple grammar expansion to extrapolate and commentate on Beckett's novel. Many of the projects were gesturing elsewhere; my read of [The Swallows of Summer](https://github.com/dariusk/NaNoGenMo/issues/39) was that it was in conversation with AI's ongoing quest to construct simulated characters in silicon as well as the intertwined relation between text adventures and mystery fiction.

In contrast, GPT-2 just delivered a truckload of ideas for free. Just backed it up to the loading dock and let you stock a warehouse's worth of story-like substances. I seem to recall that my thought at the time was that generating a novel with an LLM didn't really fit in the spirit of NaNoGenMo's "do it from scratch" ethos. It was all a bit batteries included, and you'd really have to train the model yourself to keep the conceptual edge.

So this year [I trained an LLM from scratch](https://huggingface.co/ikarth/openpd-gpt2-v1).

Part of it was that I wanted to train a model for other reasons and it happened to coincide with November. Part of it was it seemed like a good idea at the time. Part of it was that I had forgotten what it was like to use those early models.

My particular personal LLM is both tiny and not particularly trained for producing novels--ironic given the number of books in the dataset, but perhaps to be expected given that I didn't do as much curation of the dataset as I could have. I was favoring "maximum public domain" and "readily available" and didn't do as much cleaning or curation as I could have. It also lacks post-training, which arguably would have been the easiest and most effective way to improve it for this particular project.

So most of the work that went into it was in building the apparatus to transform the raw text into something that almost resembles a novel.

Which was quite a lot as it turned out. I don't particularly recommend my method of playing whack-a-mole with each emination of the model that happened to send it off into horrifically tangential trajectories. The best way to do it, at least following my "hit the talled nail" approach, was to just generate-and-test to filter out the failures. It was particularly prone to put long strings of blank spaces. I still haven't quite fixed the newline handling, though the performance improved quite a bit once I added proper word wrapping.

The tiny context length was another limitation. It was hard to keep it on track because it simply couldn't see enough tokens to hold an entire chapter, let alone an entire novel. I had a tremendous amount of bugs just managing the chapter transitions. Also, exceeding the context length on my GPU tended to blue screen the entire computer.

It didn't help that debugging the language output was at the speed of generation.

It wasn't really a labor-saving project, given how much of the month was spent kludging together patches for each little issue as it occured.

The end result [Mizzenmast Hill's Daughter, Mizzenmast Hill: The Murder o' Moby Dick
](https://github.com/ikarth/write-a-novel/raw/refs/heads/main/output/novel_1796102945.5239022.txt), is as novel-shaped as I was aiming for, though there's quite a lot of possible improvements on the table. The [code](https://github.com/ikarth/write-a-novel/tree/main) is, of course, available.

I don't think this is a definitive answer for the future of NaNoGenMo. There are still a great many possibilities for using code and generativity that remain to be explored. I've got a number of ideas myself.

