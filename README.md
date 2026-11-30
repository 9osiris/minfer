minfer - tiny transformer inference engine in c++ [educational project]

disclaimer: this is a toy. it runs a real transformer forward pass but the weights are random unless you train your own, so it babbles. i built it to learn how inference actually works, not to ship a model.

why i made this
i kept building the pieces around inference, tokenizer, kv cache, batching, speculative decoding, and i still had never written the actual transformer. so i did. byte level vocab, rope, swiglu, kv cache, greedy and sampled decoding, all in a small c++ codebase with no deps. i avoided pulling in torch or any real framework because the whole point was to see every matmul. the checkpoint format is just a header plus raw floats so you can poke at it with anything.

the guide
build it:
  make

make a random model (d=128, 2 layers, 4 heads, about 1.2m params):
  ./minfer init

generate some text (it will be gibberish, the weights are random):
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
  generate takes --model, --tokens, --temp, --top-k, --top-p, --seed. temp 0 means greedy. token 0 is eos, byte 0 in the prompt is the same id, keep that in mind.
  the checkpoint is a little binary format: magic MINF, version, config, then every weight in a fixed order. tok_emb is also the lm head, tied weights, one less matrix to carry.

what it does not do: no training, no real weights, no bf16, no batching. those are separate projects in this lane (tokkit, kvblocks, batchd, draft, flash) and the follow ups are in the issues.
