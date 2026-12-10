"""Deeper conceptual inserts for the independent course; no runtime changes."""


EXTRA = {
    5: ('Batching requires masks, not just equal shapes',
        'Two sentences of lengths 3 and 5 may be padded to a [2,5] token array. Padding fills storage; an attention mask identifies positions that should not contribute. The last array column is not always the last real token. Position IDs, padding side and selection of final logits must agree with the model/runtime. Accidentally attending to padding can produce plausible but incorrect answers.'),
    7: ('Tokens are not words, and roles are not security boundaries',
        'Source code, JSON punctuation, Markdown fences and role delimiters all contribute to token counts. A “short” code example can exceed a 128-token reply budget. Count using the exact tokenizer, not character counts or a universal words-to-tokens multiplier. Special tokens mark message boundaries or control behavior; they do not independently enforce permissions. A malicious instruction inside a retrieved document remains untrusted even if wrapped in a user message.'),
    8: ('Base, instruction-tuned and multimodal checkpoints',
        'A base model mainly learns text continuation. Instruction tuning teaches response patterns; preference/reward-based post-training can further shape behavior. These stages change learned weights, not the GPU execution API. A reasoning model is not defined simply by its parameter count; see section 44. Multimodal models additionally encode images/audio into features or input units and may need modality-specific operators and positional rules. A text-only loader cannot gain image understanding by accepting an image filename.'),
    11: ('Advertised context versus useful context',
        'A model’s configured position ceiling, its documented/trained context range, the engine’s session allocation and its usable accuracy at long lengths are different limits. Raising an integer does not establish positional extrapolation or reliable recall. “Lost in the middle” describes weaker use of some information inside a long prompt. Test facts at the beginning, middle and end; compare with shorter focused inputs. More context can mean more memory and work without more useful information.'),
    12: ('Search and constraints are separate from truth',
        'Beam search keeps several candidate continuations, scores them using accumulated token log-probabilities and prunes them. It uses more work/state and is not a guarantee of the best factual answer; length normalization and stop policies matter. Grammar-constrained decoding masks tokens that would violate an allowed syntax. Producing valid JSON proves neither correct field values nor safe tool arguments. Validate syntax, schema and task meaning separately.'),
    13: ('Why a reply can stop in the middle',
        'A reply budget is a maximum, not a promise of a complete sentence or program. Distinguish EOS/stop, token-budget exhaustion, context exhaustion, cancellation and an execution error. At a 128-token cap, valid code may be followed by a half-written output example. Check the reported finish reason before blaming the model or GPU. Prompting “finish the program” cannot override an enforced runtime cap; increase the supported budget or split the task.'),
    14: ('A practical input/output budget',
        'The context window contains the serialized prompt plus generated continuation, not just the last user message. For a 2048-position session, an application conservatively reserving 512 output tokens leaves 1536 for system instructions, history, new input and template tokens. In many APIs, max_new_tokens limits newly generated tokens; max_length may instead count prompt plus output. Other APIs use different names or reasoning-inclusive policies. Read the actual contract. A long input can force history trimming, rejection or a smaller reply reserve.'),
    16: ('Reply length is not the same as VRAM capacity',
        'With a static 2048-position cache already allocated, changing the reply cap from 128 to 512 does not allocate another model or automatically enlarge that cache. It allows more decode work and leaves less prompt/history room under a reservation policy. Dynamic/paged caches can allocate more as a reply grows. At an illustrative 12 tok/s, 512 decode tokens take roughly 43 seconds before other overhead; actual EOS may end earlier. Increasing context capacity, concurrency or live cache usage is a separate memory decision.'),
    25: ('Benchmark the stopping policy too',
        'A fixed-length throughput test may intentionally continue after EOS to produce equal token counts. A real chat should stop at its specified end marker. Those are different workloads. Record whether token counts include EOS, post-EOS work, speculative queues and reasoning tokens. Compare visible answers only up to the intended stop. A fast stream after the answer ended is not better user experience.'),
    27: ('Distillation and LoRA are not quantization',
        'Distillation trains a student using a teacher’s outputs or other supervision. A smaller student can learn useful behavior, but does not inherit all teacher capabilities by copying a name; evaluate its actual checkpoint. Quantization approximates numerical representation. They can be combined, but solve different problems.'),
    31: ('Why a correct engine can hallucinate',
        'Hallucination means output that is unsupported or wrong for the task. A model predicts plausible continuation, not a database-certified fact. Missing evidence, training limitations and mistaken generalizations can all matter. More parameters, lower temperature and longer reasoning do not guarantee truth. Token log-probability is not automatically calibrated answer confidence. Require evidence for factual tasks, execute coding tests safely and measure abstention when the available information is insufficient.'),
    32: ('Reasoning changes the timing boundary',
        'A server can begin computing or generating reasoning before a user sees final-answer text. Distinguish first generated token, first network chunk and first visible answer token. Hiding a reasoning field does not eliminate its compute. Report total generated work and useful visible output separately; otherwise two systems with similar headline tok/s may feel very different to users.'),
    35: ('RAG, as an actual pipeline',
        'Split documents into useful chunks, store/search them using embeddings and/or lexical retrieval, optionally rerank candidates, then insert selected evidence into the prompt. An embedding is a learned numerical representation; similarity is not a truth test. For a failed answer, first ask whether retrieval found the right evidence, then whether generation used it correctly. Retrieve within document permissions, retain source IDs, control duplicate/stale chunks and account for their tokens. RAG adds current evidence without changing weights, but can still retrieve irrelevant text or follow injected instructions.'),
    36: ('Tool calling and agents need an outer control loop',
        'The model proposes a function name and arguments; the application validates them, checks permissions, executes an allowed operation and returns its result. The model predicts again. Printing a function name does not execute it. An agent repeats these steps toward a goal: bound iterations, time, spending and retries, and distrust tool results. A reasoning checkpoint does not automatically provide a tool runtime.'),
    39: ('Two more experiments: truncation and reasoning budgets',
        'Generate the same short program with reply caps 32, 128 and 512; record token count, finish reason and whether the code is complete. Keep context and prompt fixed. Next, in a separate runtime that supports a reasoning checkpoint’s documented mode and sampler, compare thinking/non-thinking on easy and difficult tasks. Record correctness, total generated tokens and time to visible answer. Do not pretend a “think carefully” prompt implements missing engine features.'),
    40: ('Support is a feature matrix, not a brand name',
        'Check architecture, tokenizer/template, precision, adapter handling, sampling, reasoning parser, stopping policy and platform separately. A checkpoint may support reasoning or tools in a mature runtime while a small engine supports only non-thinking greedy text. Silent omission of an unsupported feature is worse than a clear rejection.'),
}


def enrich(number, namespace):
    if number in EXTRA:
        title, text = EXTRA[number]
        namespace['h'](title)
        namespace['p'](text)
    if number == 27:
        namespace['p']('LoRA trains small matrices A/B rather than every base weight: W′ = W + sBA, where s scales the update. At inference, merge the update into weights or apply it separately with extra work/storage. Quantized merging needs compatible precision handling. Adapters must match their base checkpoint and change cache identity. Infen does not implement adapter loading.')
