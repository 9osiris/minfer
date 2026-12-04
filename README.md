minfer - tiny transformer inference engine in c++ [educational project]

disclaimer: this is a toy. it runs a real transformer forward pass and it can train one too, but the weights start random and a tiny model on a tiny corpus only learns the shape of the text, so it babbles in the accent of whatever you fed it. i built it to learn how inference actually works, not to ship a model.

why i made this
i kept building the pieces around inference, tokenizer, kv cache, batching, speculative decoding, and i still had never written the actual transformer. so i did. byte level vocab, rope, swiglu, kv cache, greedy and sampled decoding, all in a small c++ codebase with no deps. i avoided pulling in torch or any real framework because the whole point was to see every matmul. the checkpoint format is just a header plus raw floats so you can poke at it with anything.

the guide
build it:
  make

make a random model (d=128, 2 layers, 4 heads, about 560k params):
  ./minfer init

train it on a text file, full backprop and adam, loss is mean cross entropy per byte:
  ./minfer train --data examples/tiny.txt --d 64 --layers 1 --heads 2 --mlp 128 --seq 32 --batch 4 --steps 200 --lr 0.01 --out examples/tiny.minf
  loss 5.5182 -> 1.8766 over 200 steps, about 4 seconds on this box. keep training from a checkpoint with --init examples/tiny.minf.
  that exact checkpoint ships in the repo as examples/tiny.minf, so you can generate from it without training first.

generate some text from the trained model (greedy, so it leans on the most learned words):
  ./minfer generate --model examples/tiny.minf --prompt "the little engine" --tokens 80 --temp 0
  the little engine and and and and and and and and and and andrond avead. aveacht arne and and and

generate some text from a random model, for comparison (it will be gibberish, the weights are random):
  ./minfer generate --prompt "hello world" --tokens 64

greedy, no sampling:
  ./minfer generate --prompt "hello world" --tokens 32 --temp 0

time it:
  ./minfer bench --tokens 128

check the engine agrees with itself (prefill vs step by step decode, determinism, checkpoint roundtrip):
  ./minfer verify

describe a checkpoint:
  ./minfer info

run the tests:
  make test

flags worth knowing:
  init takes --d, --layers, --heads, --mlp, --ctx, --seed, --out. d has to split evenly across heads and the head dim has to be even, rope works on pairs.
  train takes --data (required, any text file, read as raw bytes), --out (default trained.bin), --init (keep training a checkpoint instead of starting random), --steps, --seq (window length, 2 to ctx), --batch, --lr, --log (print loss every n steps, 0 is quiet), plus the same --d, --layers, --heads, --mlp, --ctx, --seed as init when starting fresh. the backprop is checked against central differences in the tests, 44 params, and a training smoke test checks the loss falls.
  generate takes --model, --tokens, --temp, --top-k, --top-p, --seed. temp 0 means greedy. token 0 is eos, byte 0 in the prompt is the same id, keep that in mind.
  the checkpoint is a little binary format: magic MINF, version, config, then every weight in a fixed order. tok_emb is also the lm head, tied weights, one less matrix to carry.

what it does not do: no bf16, no batching. those are separate projects in this lane (tokkit, kvblocks, batchd, draft, flash) and the follow ups are in the issues.
