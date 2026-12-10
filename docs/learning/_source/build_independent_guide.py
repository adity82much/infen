"""Revise the same DOCX into an independent course. No PDF is produced."""
from learning_layout import *
import re
from course_extensions import enrich

base_page = page
def page(number, part, title, goal):
    enrich(number - 1, globals())
    base_page(number, part, title, goal)

p('A GUIDED PATH FROM FIRST PRINCIPLES TO PRODUCTION').runs[0].font.color.rgb = RGBColor.from_string(TEAL)
doc.add_paragraph('Inference\nEngineering', 'Title')
p('Understand the model. Understand the machine. Build a reliable system.', 'Subtitle')
fig('scope-v2', 'The complete field is broader than one repository or one inference library.')
p('This guide assumes basic programming and a little ML vocabulary, not systems expertise. It explains ideas in ordinary language, then introduces the technical names you will encounter in papers, code and interviews. Numerical examples use tiny arrays so you can check them yourself.')
note('What “0 → 100” means here', 'A connected learning path: foundations → execution → optimization → serving → practical study. A compact guide will not make you an expert; the exercises and linked courses turn understanding into independent skill.')
p('The main text is runtime-independent. Infen appears only in a short optional case study near the end. Examples distinguish mathematical facts, illustrative estimates, implementation choices and measured results.')
p('Independent learning edition • Revised October 2026', 'Caption')

page(2, 'Start here', 'Your learning map', 'you know what to learn, in what order, and what you should produce.')
p('Inference engineering has two halves. First, make a trained numerical function execute correctly and efficiently. Second, deliver its output predictably under real workloads. Learning only prompts misses the numerical systems; learning only GPU kernels misses reliability and users. You will connect both.')
table(['Stage', 'Sections', 'You should be able to…'], [
 ['Understand the model', '03–15', 'Trace text → numbers → attention → next token; explain caching.'],
 ['Understand execution', '16–25', 'Budget memory, explain hardware bottlenecks, read kernel/graph terminology.'],
 ['Understand optimization', '26–31', 'Compare compression, speculation, scaling, correctness and quality.'],
 ['Understand production', '32–38', 'Reason about queues, batching, cache allocation and service failures.'],
 ['Become independent', '39–45', 'Build experiments, study reasoning budgets and defend your conclusions.'],
], [1.5, .9, 4.2])
h('How to read without getting buried')
p('Read the explanation first. Then work the numerical example on paper or run the explicitly labelled Python snippet. A formula is a compact summary of an idea you already understand, not something to memorize blindly. Keep a notebook with three headings: what goes in, what happens, and what comes out.')
p('Prerequisites to refresh when needed: Python lists/functions, vectors and matrix multiplication, exponentials and probabilities, and bytes versus memory addresses. Advanced calculus is not needed to follow inference. Understanding training helps explain where weights come from, but this course does not ask you to train a useful large model.')
p('For quick navigation in Word, choose View → Navigation Pane and select a chapter heading. The free resource lists are in sections 42–43; their titles are clickable links.')
p('For the issues you will encounter immediately: read sections 7 and 12–16 for tokens, stopping and context budgets; 27 for adapters/distillation; 31 for hallucinations; 35–36 for RAG/tools; and 44 for reasoning models. Read section 44 after section 12 if reasoning is your first interest.')
note('Use active recall', 'After each section, explain it out loud without looking. If your explanation relies on an unexplained acronym, return to the meaning. One working experiment is worth more than ten videos watched passively.')

page(3, 'Model foundations', 'Training is learning; inference is applying', 'you can separate parameters, inputs, activations and outputs.')
p('Consider a tiny model y = w₁x₁ + w₂x₂ + b. The input features x describe an example. The weights w and bias b are parameters learned from training data. During training, the program compares predictions with targets, computes gradients and updates parameters. During ordinary inference, it applies the fixed parameters to new input. No weight update is required.')
code('''
    # A fixed learned function; no training happens here.
    weights = [2.0, -1.0]
    bias = 0.5
    features = [3.0, 4.0]
    prediction = sum(w*x for w, x in zip(weights, features)) + bias
    print(prediction)  # 2.5
''', 'Runnable Python — a toy forward pass')
p('A forward pass computes predictions. Activations are temporary intermediate numbers created during that computation. Parameters persist between requests; activations usually do not. A language model also creates per-request cached state, which persists during generation but is not a learned parameter.')
h('What disappears at inference time?')
p('You normally do not need backward passes, gradient buffers or optimizer state. That can reduce memory substantially compared with training. However, weights, intermediate activations, caches and runtime workspace still occupy memory. “No training” does not mean “no expensive computation.”')
p('In frameworks, evaluation mode and disabled gradient tracking are separate controls. In PyTorch, model.eval() changes behavior such as dropout, while torch.inference_mode() disables gradient-related bookkeeping for its scope. One does not automatically replace the other. The exact needs depend on the model.')
note('Do not confuse adaptation with execution', 'Fine-tuning changes weights. Prompting changes inputs. Retrieval adds external context to inputs. Inference optimization changes how computation is executed. They can be combined, but solve different problems.')

page(4, 'Model foundations', 'What the inference-engineering domain includes', 'you can distinguish a model, runtime, service and application.')
p('A model is a numerical architecture plus learned parameters. A checkpoint saves those parameters and associated metadata. A runtime or engine loads supported artifacts, executes the operators and manages device resources. A serving system accepts requests, schedules them and returns outputs. An application uses those outputs for a user task.')
fig('scope-v2', 'Each boundary introduces different engineering responsibilities.')
p('Inference is not limited to chat models. An image classifier may return class scores in one pass. An embedding model maps a sentence into a vector used for search. Speech systems process audio, sometimes with streaming state. A diffusion model repeatedly denoises an image representation. A language model generates tokens autoregressively: each prediction influences the next input.')
p('This guide focuses on decoder-only language models because they expose many important systems problems: large parameters, repeated steps, long-lived cache, variable output lengths and interactive streaming. The same tensor, memory, profiling and reliability principles transfer to other model types, but their workloads and state differ.')
h('Three different definitions of success')
bullets(['Numerical correctness: execute the intended model and preserve supported semantics.',
 'Performance: achieve useful latency, throughput and memory usage on a defined workload.',
 'Product reliability: isolate users, handle overload/failure and produce useful task results.'])
note('A common mistake', 'A good-looking chatbot demo does not prove a correct runtime, and a fast matrix kernel does not prove a dependable service. You need evidence at each boundary.')

page(5, 'Model foundations', 'Tensors: values, dimensions and layout', 'you can read shapes without treating them as mysterious notation.')
p('A tensor is a numerical array. A scalar is one number; a vector is a list; a matrix is a grid. More axes represent additional organization. In [B, T, D], B may mean independent sequences, T token positions and D features per position. A shape [2, 3, 4] contains 24 elements, but those elements are not automatically 24 bytes: the dtype decides each element’s size.')
fig('tensor-v2', 'An operator needs both meaningful dimensions and correct physical access.')
p('Dtype means numerical representation, such as FP32 or an integer token ID. Strides describe how far to move in storage when an index changes. A transpose can change a view’s shape and strides without copying data. A contiguous layout places values in a regular order expected by a kernel. Treating a transposed view as if it were contiguous reads the wrong values.')
table(['Example', 'Meaning'], [
 ['Token IDs [B, T]', 'Integers indexing a vocabulary; not hidden features.'],
 ['Hidden state [B, T, D]', 'One D-feature vector for each token position.'],
 ['Projection W [O, D]', 'O output-feature rows, each reading D inputs.'],
 ['Attention Q [B, H, T, d]', 'H heads, each with head width d.'],
], [2.4, 4.2])
p('Broadcasting lets an operator apply a smaller tensor across compatible larger axes, for example adding one bias vector to every token row. It avoids writing a full duplicate bias matrix, but an accidental broadcast can hide a shape bug. Check what each axis means, not just whether a library accepts the expression.')
note('Quick exercise', 'A [2, 3, 4] FP32 tensor contains 24 × 4 = 96 payload bytes. Metadata, alignment and allocator overhead are additional. Explain why changing FP32 to BF16 changes bytes but not element count.')

page(6, 'Model foundations', 'The workhorse: matrix multiplication', 'you understand projections, GEMV/GEMM and why batching can help.')
p('A linear projection forms each output feature as a weighted sum of input features. If W has shape [O, D] and x has D elements, y has O elements. The weights specify which input features contribute to each output. This is how the model constructs new representations rather than simply copying token IDs.')
code('''
    x = [2.0, -1.0]
    W = [[1.0, 3.0], [4.0, 2.0]]
    y = [sum(w*v for w, v in zip(row, x)) for row in W]
    print(y)  # [-1.0, 6.0]
''', 'Runnable Python — two learned output rows')
p('GEMV means general matrix–vector multiplication: a useful description of one-token projections. GEMM means general matrix–matrix multiplication: several input rows projected together. If X is [T, D] and weights are stored [O, D], then Y = XWᵀ is [T, O]. The transpose symbol describes mathematical orientation; implementation layouts vary.')
h('Count approximate work before timing')
p('A dense [M, K] times [K, N] multiplication performs approximately 2MKN floating-point operations: one multiply and one add for each contribution. This is an operation count, not elapsed time. Memory movement, available kernels, launch overhead and hardware utilization decide how quickly it completes.')
p('Suppose one weight is used for one token row. The runtime loads that weight to perform a multiply. If eight known token rows are processed together, it can potentially reuse the loaded weight across eight rows. That improves work per byte moved. It explains why a model may process prompt tokens more efficiently than generating a single continuation token at a time.')
note('Layout choice matters', 'Different libraries store weights differently or transform them during preparation. A fast kernel is useful only if its dimension/layout contract matches the model. Verify the tiny example before optimizing the large one.')

page(7, 'Model foundations', 'Text becomes tokens, not “understanding bytes”', 'you know what the tokenizer does and why it must match the model.')
p('Neural networks operate on numbers. A tokenizer splits text into vocabulary units and assigns integer IDs. These units may be full words, fragments, punctuation or byte sequences. There is no universal ratio of words to tokens; language, spelling, formatting and the tokenizer affect the count.')
p('For example, a made-up vocabulary might tokenize “unhelpful” as [“un”, “help”, “ful”]. Another vocabulary might use one token or different fragments. Those pieces and IDs are illustrative, not the output of a particular tokenizer. ID 42 means “use embedding row 42”; changing the vocabulary while keeping weights can change what row 42 is supposed to represent.')
h('BPE in ordinary language')
p('Byte-pair encoding learns frequently useful merges of smaller units. Encoding applies those rules; decoding turns selected IDs back into text units. The tokenizer is a separate artifact with its own vocabulary, merge rules and special-token behavior. It is not a small transformer operating before the main transformer.')
p('Chat templates serialize roles and conversation boundaries into the format used by a chat-tuned checkpoint. System/user/assistant delimiters and the assistant generation prefix are part of the model input. A base completion model, a thinking chat model and a non-thinking instruction model may expect different formatting.')
code('''
    system: You are a concise assistant.
    user: Explain why the sky appears blue.
    assistant: [the model continues here]
''', 'Conceptual conversation structure — real delimiter strings are checkpoint-specific')
p('Streaming adds a boundary issue: one token may end in incomplete UTF-8 bytes. UTF-8 encodes Unicode characters using variable-length byte sequences. A decoder buffers incomplete bytes until a valid character is available. Emitting each token as a separate string can damage Unicode text. Context budgeting must include role/template tokens as well as visible user text.')
note('Checkpoint compatibility rule', 'Weights, tokenizer, special-token IDs and chat template form a compatible set. An apparently reasonable answer does not prove that mismatched artifacts are correct.')

page(8, 'Model foundations', 'Checkpoints and the loading pipeline', 'you can explain what must happen before the first request.')
p('A checkpoint is a saved representation of model parameters, not the running model itself. Configuration identifies layer counts, widths, attention layout, positional rules and sometimes expected numerical type. A loader connects named tensors to the runtime’s operator implementation, verifies them and prepares device-compatible storage.')
table(['Artifact', 'What it supplies', 'What it does not prove'], [
 ['Configuration', 'Architecture and semantic settings', 'That the runtime supports every option.'],
 ['Weight file(s)', 'Named arrays and dtypes', 'That all required tensors/shapes are correct.'],
 ['Tokenizer/template', 'Text/ID mapping and chat serialization', 'That another checkpoint can use it.'],
 ['Manifest/revision', 'A reproducible asset identity', 'That the model has useful task quality.'],
], [1.4, 2.65, 2.55])
p('Safetensors stores tensor metadata plus raw arrays and avoids Python-pickle-style object execution. That is useful, but still validate sizes, offsets, overlaps, dtype, shapes and complete inventory. Sharded checkpoints split tensors across multiple files; an index maps names to files. Loading one shard is not loading the full model.')
p('GGUF is a different artifact format used widely by local runtimes; it includes model metadata and supported quantized layouts. ONNX commonly represents a computation graph and associated weights. A format is not a universal promise of architecture support. Converting a file requires preserving operator, tokenizer, positional and precision semantics.')
h('The preparation sequence')
p('Identify hardware → validate config and tokenizer → inspect weight inventory → materialize or map supported storage → transform/pack where needed → upload device buffers → create pipelines → allocate bounded request workspace → report ready. Large temporary host copies can make startup RAM much higher than steady-state GPU usage.')
note('Operational lesson', 'Load once and reuse safely. Pin a checkpoint revision and verify hashes. Reject unsupported features early rather than silently discarding a bias or using a wrong positional rule.')

page(9, 'Model foundations', 'Inside a transformer block', 'you can name the major operators and explain their jobs.')
p('An embedding lookup turns each token ID into a learned feature vector. A decoder stack repeatedly transforms those vectors. The numbers are features learned by training, not human-labelled slots such as “grammar” or “truth.” Later features depend on earlier context through attention.')
fig('block-v2', 'A modern pre-normalized decoder pattern. Norm and activation details differ across model families.')
p('Normalization controls feature scale. LayerNorm uses a mean and variance; RMSNorm uses a root-mean-square magnitude with a learned scale. An MLP, or feed-forward branch, mixes features at each position using learned projections and a nonlinear activation. Gated designs commonly form SiLU(gate) × up, then project down. SiLU is a smooth nonlinear function; it prevents a stack of projections from remaining only one big linear transform.')
p('A residual connection adds a branch’s input back to its output. Instead of forcing every branch to replace the entire representation, it lets the model preserve and refine features. Different layers have their own weights even when their architecture repeats.')
h('Architecture names explain different jobs')
p('An encoder can examine the full available input, useful for many embedding/classification tasks. A decoder-only model predicts next tokens with causal masking. An encoder–decoder model first represents a source input and then generates a target, often with cross-attention to the source. Do not copy an encoder–decoder diagram and assume every chat model contains that exact structure.')
note('What the engine implements', 'The runtime executes embeddings, projections, normalization, activation, attention and residual operations in the correct order. It is implementing a trained forward graph, not inventing the model’s behavior at runtime.')

page(10, 'Model foundations', 'Attention, worked through with numbers', 'query/key scores and weighted values no longer feel abstract.')
p('A query expresses what one position is looking for in feature space. A key describes how another position can be matched. A value carries the feature information that can be mixed into the result. All three are learned projections, not hand-written labels.')
fig('attention-v2', 'The scores decide mixing weights; the output mixes value vectors, not keys.')
p('For q = [1, 0], k₀ = [1, 0] and k₁ = [0, 1], the dot products are [1, 0]. Head width d = 2, so divide by √2 to obtain approximately [0.707, 0]. Softmax exponentiates and normalizes these numbers: [2.028, 1] / 3.028 ≈ [0.670, 0.330].')
p('Now use v₀ = [10, 0] and v₁ = [0, 10]. The weighted mixture is 0.670v₀ + 0.330v₁ = [6.70, 3.30]. Both positions contribute; one contributes more. This tiny example demonstrates the mechanism, not a claim that attention weights are a reliable human explanation of an answer.')
code('''
    import math
    scores = [1 / math.sqrt(2), 0.0]
    exps = [math.exp(s - max(scores)) for s in scores]
    probs = [e / sum(exps) for e in exps]
    print([round(10*p, 2) for p in probs])  # [6.7, 3.3]
''', 'Runnable Python — stable softmax and the example’s output')
p('Subtracting the largest score before exponentiating leaves softmax unchanged mathematically but reduces overflow risk. Many heads perform attention in different learned feature subspaces. Their outputs are combined through an output projection. More heads do not mean separate independent minds.')
note('Formula after the intuition', 'Attention(Q,K,V) = softmax(QKᵀ / √d + causal_mask)V. The additive mask uses a prohibitive negative score for forbidden positions; it is not ordinary multiplication by a zero/one mask before softmax.')

page(11, 'Model foundations', 'Causality, position and attention heads', 'you see how ordering and head sharing affect execution and memory.')
p('A next-token model must not see future tokens while predicting a position. Causal masking allows keys at positions j ≤ i for query position i. With three input positions, the allowed pairs are [yes,no,no], [yes,yes,no], [yes,yes,yes]. This still applies when a prefill kernel has already computed all keys in a tile.')
p('Position information distinguishes order. Without a suitable position mechanism, attention alone has difficulty distinguishing the arrangement of the same token features. Some models add positional vectors. Rotary position embeddings, or RoPE, rotate pairs of Q/K features with position-dependent angles; their interactions encode relative-position information. The exact pairing, angles and absolute positions must match the checkpoint.')
h('MHA, MQA and GQA')
table(['Architecture', 'Query versus KV heads', 'Consequence'], [
 ['MHA: multi-head attention', 'Each query head has its own KV head', 'More K/V storage.'],
 ['MQA: multi-query attention', 'Many query heads share one KV head', 'Much smaller KV payload.'],
 ['GQA: grouped-query attention', 'Groups of query heads share KV heads', 'A middle ground used by many models.'],
], [2.15, 2.65, 1.8])
p('For example, 16 query heads with 8 KV heads use two queries per KV group. Cache storage depends on the eight KV heads, not sixteen query heads. You cannot simply change those counts in a configuration file to save memory: the model’s learned projection tensors and architecture must support the change.')
p('A sliding-window model attends only to a restricted recent region in applicable layers; a full-attention model may need the whole visible prefix. This changes memory and semantics. Increasing a context field or silently discarding old KV does not automatically turn a full-attention checkpoint into a reliable long-context/sliding-window model.')
note('Implementation pitfall', 'Prefill starting at position p must use p, p+1, …; cached decode must use the next correct absolute position. Wrong positions often appear first as long-context or split-prefill mismatches.')

page(12, 'Model foundations', 'Logits and the choice of the next token', 'you can distinguish model scores from the generation policy.')
p('The final hidden vector is projected to one score per vocabulary ID. These scores are logits: unrestricted real numbers, not probabilities and not truth scores. With tied embeddings, input embedding weights are reused for the output projection. With untied embeddings, a distinct output matrix must be loaded.')
p('Greedy decoding picks the ID with the largest logit. Softmax preserves ordering, so computing vocabulary probabilities is unnecessary if all you need is argmax. A tie rule makes equal-score choices defined. Greedy is predictable for testing, but can repeat and does not guarantee the globally best sentence.')
code('''
    import math
    def softmax(scores, temperature=1.0):
        scaled = [s / temperature for s in scores]
        exps = [math.exp(s - max(scaled)) for s in scaled]
        return [e / sum(exps) for e in exps]
    print([round(p, 3) for p in softmax([2, 1, 0])])
    # [0.665, 0.245, 0.09]
''', 'Runnable Python — temperature must be greater than zero')
p('Sampling draws an ID from a probability distribution rather than always choosing the maximum. Temperature divides logits: lower positive values sharpen probabilities; higher values flatten them. “Temperature zero” is commonly an API convention for greedy selection, not a valid division by zero.')
p('Top-k keeps a fixed number of highest-scoring candidates. Top-p keeps a high-probability set whose cumulative mass reaches a chosen threshold, then renormalizes. Their order and exact conventions are runtime-specific. Repetition penalties and grammar-constrained decoding further modify selection; each needs a documented contract.')
p('Seeded randomness helps reproduce sampling, but different kernels/devices can change near-tied probabilities. A stop policy can end on an end-of-sequence (EOS) token, specified IDs/strings, a token budget or cancellation. Streaming string stops need careful handling across token boundaries.')
note('Quality caveat', 'A high next-token probability means the model favors that continuation given context. It does not certify that the resulting statement is factually correct.')

page(13, 'Model foundations', 'The complete generation loop', 'you can trace a request without depending on a particular library.')
fig('request', 'Formatting, tokenization and numerical execution are separate parts of one request.')
code('''
    engine = load_and_prepare_model_once()
    ids = tokenize(format_messages(messages))
    session = allocate_bounded_request_state()
    scores = engine.prefill(ids, session)
    for _ in range(reply_budget):
        token = choose_token(scores, policy)
        if token_is_stop(token): break
        emit_incremental_text(token)
        scores = engine.decode_one(token, session)
''')
p('The last line is conceptually required only if you will predict another token. A practical implementation avoids unnecessary final work and handles cancellation, capacity, failures and streaming callbacks. The pseudocode explains the dependency chain; it does not promise any library’s exact API.')
p('Notice three reusable lifetimes. The engine’s loaded immutable weights last across requests. A session’s cache lasts across the request’s steps. Temporary work buffers last until their consumers finish and may be reused safely. Confusing those lifetimes causes reload overhead, context leakage or stale results.')
p('Prefill already predicts the first output token at the final prompt position. That first emitted token has not yet been consumed as a new model input. If P prompt tokens lead to G emitted tokens, an implementation that stops before consuming the final output uses P + G − 1 input/cache positions. Other API bookkeeping can include extra final processing; define the contract rather than assuming a universal off-by-one.')
note('Self-check', 'Point to where text becomes IDs, where predictions become IDs, and where IDs become text again. These are different operations with different correctness tests.')

page(14, 'Execution foundations', 'Prefill and decode need different strategies', 'you understand two performance regimes in one model.')
fig('prefill', 'Known prompt rows can be tiled; unknown generated tokens form a dependency chain.')
p('Prefill processes a prompt whose IDs are all known. Many projection rows can share loaded weights, and efficient attention can process causal tiles. Decode processes newly selected tokens incrementally. Ordinary generation cannot process B before A has been selected, although each step contains extensive parallel numerical work.')
p('At longer prompts, full attention examines many query/key pairs: pairwise work grows roughly with prompt length squared. With cached one-token decode, each query scans the visible keys, so attention work per step grows roughly linearly with used context. Projection and MLP costs do not vanish. These are broad operation-count trends, not exact measured runtimes.')
h('Separate four different sizes')
table(['Size', 'Meaning'], [
 ['Context capacity', 'A session’s supported/reserved token-position limit.'],
 ['Prompt length', 'Actual input tokens including formatting/history.'],
 ['Prefill chunk/tile', 'Known prompt positions handled by one invocation/kernel group.'],
 ['Serving batch size', 'Independent requests combined into scheduled model work.'],
], [2.0, 4.6])
p('A small tile is not a multi-user batch. Chunking a long prefill can bound temporary workspace, make cancellation more responsive and allow other requests to get turns, but may add launches and coordination. Choosing a chunk size is a workload and scheduling decision, not just a math setting.')
note('A useful comparison', '“Prompt tokens per second” and “generated tokens per second” measure different work. Report prompt latency and output pace separately, particularly when an optimization helps only one phase.')

page(15, 'Execution foundations', 'KV caching: why old work can be reused', 'you can explain what caching saves and what it still costs.')
p('In a causal decoder, a previously processed position does not gain information from future tokens. Its layer-specific key and value vectors can therefore be retained. For the new position, compute new Q/K/V, append its K/V and use the current query to attend to the available cache. The previous positions’ projections and hidden computations need not be recomputed for each new output.')
fig('cache', 'A basic cache’s logical visibility can be committed only after a complete successful forward.')
p('Each layer has its own cache because each layer’s representations differ. Cache entries are numerical features, not stored sentences and not a search index. They are derived from the exact weights, positions and input prefix. Reusing them with a different model or an incompatible prefix is incorrect.')
p('Caching saves computation but spends memory. One new token adds keys and values in every applicable layer. Attention still reads visible cached data, so output pace can slow as context grows. A model’s advertised context limit does not guarantee that your memory budget or latency target can accommodate it.')
h('Three distinct cache policies')
p('A static cache reserves a maximum size up front; a dynamic cache grows as needed; a paged cache manages fixed-size blocks that can be physically scattered. A sliding-window cache is valid only for appropriate model/layer semantics. Allocation policy and attention semantics are related but not the same thing.')
note('Conversation reuse is a separate feature', 'An engine can cache within one generation yet reprocess the whole history on the next turn. Cross-turn/prefix caching requires exact prefix matching and lifecycle management; a persistent chat transcript alone does not provide it.')

page(16, 'Execution foundations', 'Memory budgeting, with a real calculation', 'you can estimate weights and KV instead of guessing whether a model fits.')
p('One byte is eight bits. Decimal GB means 10⁹ bytes; binary GiB means 2³⁰ bytes. MiB means 2²⁰ bytes. Model names usually approximate parameter counts; actual loaded tensors decide the payload. Always state your units and add runtime overhead separately.')
p('For an illustrative 600-million-parameter dense model: FP32 weights require 600M × 4 = 2.4 GB ≈ 2.24 GiB; BF16/FP16 require 1.2 GB ≈ 1.12 GiB. Eight-bit payload is 0.6 GB, four-bit payload is 0.3 GB, before scales, padding and tensors kept at higher precision. These are payload estimates, not full memory-use measurements.')
h('Derive KV storage from the architecture')
p('For uniform full-attention layers, KV bytes = 2 × L × C × Hkv × d × b × B. The 2 counts keys and values; L is layers; C is reserved or used positions; Hkv is KV heads; d is head width; b is bytes per cached element; B is independent sequences. Mixed layer types require summing their individual sizes.')
code('''
    layers, capacity, kv_heads, head_width = 28, 2048, 8, 128
    bytes_per_element, sequences = 4, 1
    kv = 2*layers*capacity*kv_heads*head_width*bytes_per_element*sequences
    print(kv // (1024**2))  # 448 MiB
''', 'Runnable Python — Qwen3-0.6B-style dimensions, FP32 KV')
p('Here each position costs 224 KiB across all layers. At 4096 positions, that cache is 896 MiB. At 2048 positions and four independent sequences, it is 1792 MiB. Quantizing weights does not change these numbers if the KV format stays FP32. Prefix sharing and paging can change actual allocation, but not magically remove the necessary live data.')
note('The complete budget', 'VRAM ≈ resident weights + allocated KV + activations/workspace + runtime/driver allocations + safety margin. Loading also uses system RAM. Check peak prefill and startup, not just an idle snapshot.')

page(17, 'Execution foundations', 'CPU, GPU, RAM and VRAM', 'you can explain why your machine’s memory is not one big interchangeable pool.')
p('A CPU is designed for flexible control flow and low-latency general tasks. A GPU runs large numbers of similar numerical operations concurrently. Neither is universally faster: tiny operations, irregular branches, transfers and setup can outweigh GPU parallelism. A language-model request still needs CPU work for formatting, tokenization, scheduling and I/O.')
fig('hierarchy-v2', 'Access costs and capacity differ across the storage hierarchy; exact sizes depend on the device.')
p('System RAM is primarily CPU-accessible memory. A discrete GPU’s VRAM holds device-resident weights, cache and workspace. Transfers between them use an interconnect such as PCIe, which is distinct from reading the GPU’s local memory. Your 32GB RAM helps loading and CPU workloads; it does not turn the RTX 3050’s 6GB VRAM into 38GB of equally fast GPU memory.')
p('Registers hold a thread’s working values. Shared memory is a manually coordinated on-chip workspace for a cooperating thread block/workgroup. Hardware caches try to retain recently useful data. Global memory means the larger device address space, usually backed by VRAM on this kind of GPU. More registers/shared memory per workgroup can reduce how many groups fit concurrently.')
h('Offloading is an implementation feature')
p('A runtime may place some layers on CPU and others on GPU, or move data explicitly. That can make a model usable but adds CPU work and/or transfer costs. Operating-system shared GPU memory is not a guarantee of efficient automatic offloading. Integrated/unified-memory machines have different physical arrangements; capacity and access patterns still matter.')
note('For your laptop', 'Begin with a small supported model and short context, leaving headroom for display/driver allocations. Laptop power limits and temperature affect speed. Do not infer backend features from the NVIDIA logo: Vulkan execution is not automatically CUDA execution.')

page(18, 'Execution foundations', 'Bottlenecks and the roofline idea', 'you can reason about work per byte before trying random optimizations.')
p('A bottleneck is the resource limiting useful progress. A compute-bound operation needs more arithmetic capacity. A bandwidth-bound operation spends its time moving data. A launch-bound workload spends too much time dispatching small operations. Real requests can switch among these regimes as prompt length, batch size and context grow.')
p('Arithmetic intensity means floating-point operations per byte moved. A simple roofline model says attainable operations/second ≤ min(peak compute, memory bandwidth × arithmetic intensity). It is an approximate upper bound, not a performance forecast. Cache reuse, kernel efficiency, transfers and launch/synchronization overhead complicate real measurements.')
h('A useful single-token thought experiment')
p('Imagine every decode step reads 1.2 GB of weights from device memory, and usable bandwidth is 120 GB/s. Weight movement alone takes at least 1.2/120 = 0.010 seconds: 10 ms. Ignoring every other cost gives an optimistic ceiling of 100 steps/second. These are invented round numbers, not measured RTX 3050 bandwidth or Infen throughput.')
p('If a projection uses two-byte weights and performs roughly one multiply plus one add per weight for one token, its weight-only intensity is approximately one operation per byte. Eight token rows with effective weight reuse raise that estimate toward eight operations per byte. Other traffic still matters. This is why batching can improve aggregate throughput without proportionally improving each user’s latency.')
h('Optimize the dominant part, not the interesting part')
p('Amdahl’s law describes the limit: if fraction f of total time is improved by factor s, overall speedup is 1 / ((1 − f) + f/s). If vocabulary projection takes 10% of a step, making it twice as fast improves the whole step only about 5.3%. Eliminating it entirely cannot exceed about 11.1%.')
note('Question to ask first', 'Where does time go, and why? A smaller file, higher theoretical FLOPS or more threads does not establish a speedup. Form a prediction, profile, change one thing and measure the whole request again.')

page(19, 'Execution foundations', 'How a GPU kernel actually runs', 'thread groups, indexing and synchronization have concrete meanings.')
p('A kernel is a program dispatched over many logical invocations. In CUDA, threads form blocks and blocks form a grid. In WGSL/Vulkan-style compute, invocations form workgroups. The vocabulary differs; the central idea is that each invocation finds its assigned data from indices and performs coordinated work.')
code('''
    i = global_invocation_index
    if i < element_count:
        output[i] = input[i] * scale
''', 'Conceptual independent-element kernel — not WGSL or CUDA source')
p('For 1000 elements and groups of 256, launch four groups: 1024 invocations. The last 24 are tails, with no corresponding element. Bounds checks prevent out-of-range reads/writes. A projection or reduction also needs cooperation, so its tail handling is more subtle than returning from this simple kernel.')
p('A barrier coordinates cooperating invocations and relevant memory visibility. If one invocation exits while others reach a required workgroup barrier, the program can violate the API’s synchronization rules. For a reduction, inactive lanes often contribute zero but still reach all required barriers. A workgroup barrier does not globally synchronize unrelated workgroups.')
p('Coalesced access means neighboring hardware lanes access nearby addresses in a way serviced efficiently by memory transactions. Divergence means lanes follow different control paths, potentially reducing useful parallel work. Occupancy describes how many warps/waves are resident relative to the hardware limit; maximum occupancy is not automatically maximum performance.')
h('Ordinary cores versus matrix units')
p('GPUs may expose specialized matrix instructions, such as NVIDIA Tensor Cores, for particular shapes and dtypes. A kernel must actually use supported instructions through its backend. Merely storing weights as BF16 does not establish Tensor Core execution. A portable compute shader may unpack BF16 and perform ordinary FP32 arithmetic instead.')
note('First GPU exercise', 'Write element-wise scaling, compare every output with a CPU reference and test sizes 0, 1, 255, 256 and 257. Only then introduce a cooperative sum. Tail shapes reveal bugs that round sizes hide.')

page(20, 'Execution foundations', 'Precision: storage is not arithmetic', 'you can distinguish FP32, FP16, BF16 and integer compression.')
p('Floating-point formats approximate real numbers using sign, exponent and fraction bits. Exponent range controls how large/small values can be; fraction precision controls detail near a given magnitude. Finite precision means rounding, overflow and underflow are part of engineering, not rare mathematical curiosities.')
table(['Format', 'Payload', 'Useful distinction'], [
 ['FP32', '4 bytes/element', '8 exponent bits, 23 fraction bits; a common reference/runtime type.'],
 ['FP16', '2 bytes/element', '5 exponent bits, 10 fraction bits; narrower range than FP32.'],
 ['BF16', '2 bytes/element', '8 exponent bits, 7 fraction bits; broad range, coarser precision.'],
 ['INT8 / packed INT4', '1 / ½ byte before overhead', 'Needs a quantization mapping and compatible kernels.'],
], [1.2, 1.65, 3.75])
p('Mixed precision uses different formats at different stages. Weights might be BF16 in memory, decoded to FP32, multiplied in FP32 and summed in FP32. Another implementation may use lower-precision matrix operations with FP32 accumulation. KV can use a different format again. Ask about storage, multiply and accumulation separately.')
p('Packing two existing BF16 values into one 32-bit word preserves their original 16-bit patterns. It is lossless relative to those BF16 values, not a promise of lossless FP32-to-BF16 conversion. Likewise, having “BF16 weights” does not mean the entire model occupies exactly two bytes per parameter: some tensors may remain FP32.')
h('Why output can change without a broken algorithm')
p('Floating-point addition is not associative: rounding can make (a+b)+c differ from a+(b+c). Parallel reductions may sum in a different order from a serial CPU loop. Small numerical changes can flip a near-tied token and later alter the whole generated answer. Use justified absolute/relative tolerances and inspect logits, not just final text.')
note('Two kinds of error', 'Implementation error means you computed the wrong intended function. Numerical approximation is a documented precision trade-off. Quantization adds another approximation. Do not loosen tests until these causes become indistinguishable.')

page(21, 'Execution foundations', 'Data movement, queues and asynchronous work', 'you understand why “the call returned” may not mean the GPU finished.')
p('Many device APIs queue commands and return before execution completes. The CPU can prepare more work while the GPU processes earlier commands. Completion must be established before the CPU reads a result or resources are reused incompatibly. A fence/event is a mechanism for observing an execution dependency or completion point.')
code('''
    upload_inputs()
    record_and_submit_device_work()
    # CPU can do unrelated work here.
    wait_for_required_completion()
    read_result()
''', 'Conceptual host/device sequence — exact APIs and mapping rules differ')
p('A timer around submission alone may measure dispatch overhead, not numerical execution. Conversely, waiting after every tiny kernel can serialize useful overlap and create a misleadingly slow implementation. Use device timing for kernel work and explicit, correctly scoped synchronization for end-to-end measurements.')
p('Keeping weights and cache resident avoids repeatedly uploading large tensors. If greedy selection is performed on-device, the host may only need one token ID, not every vocabulary logit. But the selected token still creates a dependency for the next ordinary decode step. Efficiently handling that small result can matter when kernels are short.')
h('Allocation and ownership are performance features')
p('A memory arena is a reusable region divided into planned buffers. A lifetime analysis can allow two temporaries to share space when their uses do not overlap. That is safe only if queued device work has finished using the earlier value. Immutable weights can be shared; mutable request state and scratch need clear ownership or explicit coordination.')
p('Pinned host memory can help certain transfer APIs by keeping host pages stable, but it consumes constrained host resources and is not automatically faster for every case. Double buffering alternates buffers so preparation can overlap consumption. These mechanisms need backend support and evidence that the workload has useful overlap.')
note('Correctness boundary', 'If a forward pass fails halfway through, do not publish partially written cache positions as valid. Commit logical state only when required work succeeds, or discard the damaged session. Reusing a buffer is not the same as safely reusing its contents.')

page(22, 'Execution foundations', 'Reductions, tiling and fusion', 'you can connect small kernel choices to memory traffic and correctness.')
p('A reduction combines many values into fewer values: sum, maximum and argmax are examples. A dot product multiplies matching elements and reduces their products. A tree reduction distributes that work across lanes. Its tie rules, bounds checks and accumulation order are part of the output contract.')
fig('fusion-v2', 'A fused implementation avoids some intermediates; it still needs correct dependencies.')
p('Tiling divides a large operation into manageable pieces. A matrix tile can load data once into fast local storage and reuse it across multiple output elements. Tile sizes balance reuse against register/shared-memory pressure. A larger tile can help one shape and hurt another, or require a special tail path.')
h('A simple traffic calculation')
p('Suppose A transforms N FP32 elements into a temporary, and B transforms that temporary into output. Ignoring cache effects, A reads 4N bytes and writes 4N; B does the same: 16N bytes total. Fusion that reads the original once and writes the final once needs 8N bytes. For one million elements, the naive traffic estimate falls from 16 MB to 8 MB.')
p('That does not guarantee a 2× request speedup. Other operators may dominate; cached intermediates may already reduce external traffic; fusion can increase registers or make a kernel harder to schedule. It also changes the places where intermediate numerical results are rounded and tested.')
p('Examples include normalization plus an adjacent operation, gated activation plus multiplication, or projection plus an epilogue such as bias. Some combinations cannot be fused easily because they require a global dependency or produce values needed elsewhere. “Fuse everything” is not a useful design rule.')
note('How to evaluate a fusion', 'Compare with a readable unfused reference, including tail dimensions and exceptional inputs. Measure device time, total request time and memory. Keep an optimization only if its benefit survives representative workloads.')

page(23, 'Execution foundations', 'FlashAttention and online softmax', 'you understand the idea without claiming it removes all quadratic work.')
p('Naive full attention can materialize a score matrix for every head, then a probability matrix. At T = 4096, one T×T FP32 matrix alone is 64 MiB per head, before other data. FlashAttention reorganizes the same attention calculation into tiles that keep small working data on-chip and avoid writing the full matrices to device memory.')
p('The obstacle is softmax normalization: each score’s final denominator depends on all allowed scores. Online softmax solves this by maintaining a running maximum m, scaled exponential sum l and weighted-value numerator u. When a tile increases the maximum, earlier sums are rescaled so they remain consistent.')
code('''
    m_new = max(m, maximum_score_in_new_tile)
    alpha = exp(m - m_new)
    p_tile = exp(tile_scores - m_new)
    l_new = alpha*l + sum(p_tile)
    u_new = alpha*u + sum(p_tile[:, None] * tile_values, axis=0)
    # After every allowed tile: output = u / l
''', 'Mathematical array pseudocode — initialization and masks are omitted here')
p('For a one-row illustration, initialize the first tile at score 2 with value 10: m=2, l=1, u=10. Add score 3 with value 20. The new maximum is 3; alpha=e⁻¹≈0.368. Then l≈1.368 and u≈23.679, so output≈17.311. This equals softmax([2,3]) applied to [10,20], within rounding.')
p('The method is exact with respect to the intended dense attention algorithm, not approximate token selection. Floating-point results need not be bit-for-bit identical to a naive implementation. Dense full-attention pairwise arithmetic still grows roughly as T²; the major advance is reduced intermediate storage and I/O, plus efficient kernel organization.')
note('Names are not proof', 'An engine may implement online softmax without implementing every optimization in the FlashAttention family. Verify the actual tiling, supported masks, precision, hardware and benchmarks before attributing a paper’s performance to your runtime.')

page(24, 'Execution foundations', 'Graphs, compilers and kernel libraries', 'you can distinguish graph optimization from command replay.')
fig('compile-v2', 'The runtime can prepare an execution plan instead of interpreting every operation from scratch.')
p('Eager execution runs operations as the program reaches them. A computation graph represents operations and their dependencies. A compiler can specialize that graph for supported shapes/devices, fuse operations, remove redundant work, select kernels and plan buffers. It must preserve model semantics, not just produce something faster.')
p('Just-in-time compilation prepares code during execution; ahead-of-time compilation prepares an artifact earlier. Specialization can exploit fixed shapes, but inputs that violate assumptions may trigger recompilation or need a fallback. A graph break returns part of the program to less optimizable execution. Compilation/startup time matters when requests or processes are short-lived.')
h('Three separate ideas that are often mixed up')
table(['Idea', 'What changes'], [
 ['Graph compilation', 'The operator program and how it maps to kernels.'],
 ['Command-graph replay', 'How previously captured device commands are resubmitted.'],
 ['Weight packing', 'Data layout to suit an operator/kernel, potentially without changing values.'],
], [2.05, 4.55])
p('CUDA Graphs are an example of command capture/replay; they can reduce repeated launch overhead under supported conditions. Replay does not by itself invent a fused attention kernel or fix poor layouts. Vulkan command buffers also organize device work, but do not imply identical capture semantics or compiler behavior.')
p('CUDA is an NVIDIA programming stack; ROCm targets supported AMD systems; Vulkan is a cross-vendor graphics/compute API; Metal serves Apple platforms. Triton is a compiler/language for writing supported accelerator kernels, not the same thing as the NVIDIA Triton Inference Server. Kernel libraries offer optimized operations with specific shape, dtype and layout contracts.')
note('Practical habit', 'Report cold preparation separately from warmed execution. Confirm that the intended compiled/kernel path is actually active, and check current backend/platform support before copying a tutorial command.')

page(25, 'Execution foundations', 'Benchmarking and profiling you can trust', 'you can design a fair comparison and explain its limits.')
p('Benchmarking measures a defined workload. Profiling explains where the time and resources went. A fast isolated kernel may be irrelevant if loading, synchronization or another operator dominates. Begin with a stable correctness baseline and a question, such as “Does reducing weight reads improve one-user decode?”')
table(['Keep fixed', 'Record separately'], [
 ['Checkpoint, template and input token IDs', 'Load/compile time versus warmed inference.'],
 ['Precision, context, output count and policy', 'Prefill, decode, memory peaks and output checks.'],
 ['Hardware/backend and workload concurrency', 'Power/thermal conditions and software versions.'],
 ['Warmup and trial procedure', 'Median, spread and any failed/rejected trials.'],
], [3.2, 3.4])
p('Warmup absorbs initial shader compilation, memory preparation and cache effects. Run repeated trials and reset request state appropriately. Pair baseline and candidate measurements in comparable conditions; interleaving their order can reduce drift. Avoid builds, games and other GPU work during a microbenchmark. Do not silently discard slow trials unless the exclusion rule was established and explained.')
h('Diagnose before editing')
p('A device timeline shows kernels, copies and gaps; CPU profiling exposes tokenization, orchestration and blocking. Hardware counters can help distinguish memory traffic from arithmetic saturation, but require careful interpretation. GPU utilization is an activity indicator, not proof of efficient use. Measure both the kernel of interest and the complete request.')
p('If you emit G output tokens, the first commonly comes from prefill. A decode-only rate may therefore count G−1 transitions divided by their measured time. Another tool may count all G outputs over total generation time. Both can be useful; they are not directly interchangeable. State the formula and timing boundary.')
note('Example conclusion', '“Candidate median rose from 27.800 to 28.455 tok/s, about 2.4%, in a matched local run; outputs matched. Thermal/OS variation remains.” This is stronger engineering than claiming universal speed from a single best trial.')

page(26, 'Optimization', 'Quantization, one value at a time', 'you can explain scales, rounding and why low-bit weights are not free speed.')
p('Quantization represents values using a restricted set of levels. A simple affine mapping is q = clamp(round(x/s) + z), followed by reconstructed value x̂ = s(q − z). Here s is a scale and z a zero-point. A symmetric scheme often uses z = 0. Real model formats may have group scales, packed codes and additional metadata.')
code('''
    values = [-1.0, -0.4, 0.3, 0.9]
    scale = max(abs(x) for x in values) / 7
    codes = [max(-7, min(7, round(x/scale))) for x in values]
    restored = [round(q*scale, 3) for q in codes]
    print(codes)     # [-7, -3, 2, 6]
    print(restored)  # [-1.0, -0.429, 0.286, 0.857]
''', 'Runnable Python — toy symmetric levels; not a checkpoint format or bit-packing implementation')
p('Those reconstruction differences are quantization error. If an outlier forces a large scale, ordinary smaller values may lose useful detail. Per-group/per-channel scales localize that trade-off at the cost of metadata and decoding work. Four-bit payload also needs actual packing: storing each code in a full integer object does not achieve half a byte per weight.')
h('What is being quantized?')
table(['Policy', 'What it changes'], [
 ['Weight-only', 'Weight storage; activations/KV may remain floating point.'],
 ['Weight + activation', 'Both projection operands, with scaling/accumulation requirements.'],
 ['KV quantization', 'Long-lived per-request state; a separate memory/quality trade-off.'],
], [2.0, 4.6])
p('A kernel can unpack/dequantize near use and calculate in floating point, or use compatible low-precision arithmetic directly. Reduced memory traffic may help, but unpacking, scales and inefficient kernels can outweigh it. Quantization is a numerical and implementation decision, not just a smaller download.')
note('Keep two validations', 'First verify the quantized kernel against its intended reconstructed weights. Then evaluate the quantized model against the higher-precision baseline on useful tasks. The first test cannot prove the second.')

page(27, 'Optimization', 'Choose a compression method by evidence', 'you can plan quantization without treating method names as magic.')
p('Post-training quantization transforms an already trained model. Some methods use representative calibration data to estimate sensitive ranges or minimize errors. Quantization-aware training exposes a model to quantization effects during further training. That is a much larger workflow than merely converting a checkpoint.')
p('GPTQ-style methods use information about layer inputs to reduce weight-quantization error. AWQ-style methods use activation information to protect influential weights/features. SmoothQuant redistributes some scaling difficulty between weights and activations. These descriptions explain motivations, not interchangeable file formats or a guarantee that every implementation uses the same kernel.')
h('A controlled evaluation workflow')
bullets(['Keep an immutable original checkpoint and record the quantization tool/version, settings and calibration source.',
 'Confirm that the target runtime supports the architecture, exact quantized layout and necessary operators.',
 'Compare peak memory, startup, prefill and decode under identical prompt/output/context settings.',
 'Evaluate task quality, long-context behavior and failure cases; retain representative results, not only attractive examples.'])
p('Calibration should resemble your inputs: English conversation may not cover code, multilingual text or long-context activations. Benchmark success does not guarantee task success. Larger low-precision models sometimes beat smaller high-precision models; test rather than assume.')
p('For your 6GB GPU, start with a known working small model before testing larger ones. In the current Infen implementation, BF16 packing is lossless relative to stored BF16 weights, while Q8/Q4 are lossy. The earlier local Q4 run changed generated text substantially; that is a warning to assess quality, not proof that all four-bit models are unusable.')
note('Decision rule', 'Choose the smallest representation that meets correctness, quality and latency targets with memory headroom. Do not pick it merely because “4-bit” sounds optimal. Check current method/backend documentation; support changes faster than the underlying concepts.')

page(28, 'Optimization', 'Speculative decoding: guess, then verify', 'you can explain acceptance, rollback and when speculation loses.')
p('Ordinary decoding has one new-token dependency per step. Speculation proposes several candidate tokens using a cheaper draft process, then lets the target model verify them together. The draft can be a smaller model, a specialized prediction head or a prompt/history lookup. It does not become the authority on the answer.')
code('''
    draft proposes:          A  B  C  D
    target greedy agrees:   A  B  X
    accept:                 A  B
    emit target correction: X
    discard draft suffix:         C  D
''', 'Conceptual greedy verification — later target scores depend on the accepted prefix')
p('A target verification pass can evaluate known candidate input positions causally. If the first disagreement occurs after A and B, scores computed after the wrong C cannot be treated as the continuation after X. Keep only the valid accepted-prefix state, restore cache visibility and continue from the correction. Correct state management is as important as choosing a good draft.')
p('For greedy decoding, comparison with the target argmax can preserve the ordinary greedy token sequence under the same numerical policy. For sampling, simply comparing sampled tokens is not generally distribution-preserving. Exact speculative sampling needs acceptance/rejection probabilities and a corrected distribution. “Verified” does not automatically mean unbiased sampling.')
h('A break-even calculation')
p('Suppose drafting costs 3 ms and a target verification round costs 15 ms. If the round emits three valid output tokens on average, cost is 18/3 = 6 ms per output token. If it emits only one, cost is 18 ms. Compare this with ordinary decoding under the same conditions. Include correction work, draft memory, extra cache and synchronization; these numbers are illustrative.')
note('Measure the actual workload', 'Repetitive text can favor n-gram drafts; novel text may not. Track accepted tokens per round and total output pace. Speculation can improve throughput, hurt it, or use memory you need for context. Keep an ordinary-decoding fallback.')

page(29, 'Optimization', 'Scaling beyond one device', 'you can distinguish replication, model splitting and communication costs.')
p('A second GPU can add capacity or throughput, but its memory is not automatically one contiguous pool. A distributed runtime must assign work and communicate results. The best strategy depends on whether the model fits, request volume, device interconnect and latency goals.')
table(['Strategy', 'How work is divided', 'Main trade-off'], [
 ['Data parallelism', 'Model replica per device; separate requests', 'More throughput; each replica needs model memory.'],
 ['Tensor parallelism', 'Parts of an operation/matrix across devices', 'Model capacity; frequent communication.'],
 ['Pipeline parallelism', 'Different layers on different devices', 'Capacity; pipeline bubbles and scheduling.'],
 ['Expert parallelism', 'MoE experts distributed by routing', 'Selective compute; routing and imbalance.'],
], [1.65, 2.5, 2.45])
p('Tensor parallelism may require an all-reduce: devices combine partial values and distribute the combined result. Communication latency is especially costly when repeated for a single token. Pipeline parallelism sends intermediate activations between layer stages; independent microbatches help keep stages busy, but one request still depends on its preceding stage.')
p('A mixture-of-experts model, or MoE, routes token representations to selected expert feed-forward branches. Only some experts may be active for each token, reducing arithmetic relative to total parameters. The inactive experts still need storage or a deliberate movement strategy. “Few active parameters” does not imply the full model fits in equally little memory.')
p('Prefill/decode disaggregation runs the two phases on different resources tuned to their workloads. Moving KV between those resources introduces a new transfer and handoff cost. It can help larger serving deployments, but is not automatically worthwhile for a single laptop or a small model.')
note('For your learning path', 'Understand one-device correctness and profiling first. Study distributed strategies conceptually now; do not buy more hardware or introduce distributed software before identifying a capacity/throughput problem that actually requires it.')

page(30, 'Optimization', 'How to prove a runtime is correct', 'you can build a validation ladder stronger than “the answer looks fine.”')
p('Generated prose is a weak numerical test: a broken operator can still produce grammatical text. Start with a tiny trusted reference and move upward. Differential testing runs equivalent inputs through two implementations. A useful oracle is independent enough that it is unlikely to share the same mistake.')
table(['Level', 'What to compare'], [
 ['Artifacts and tokenizer', 'Tensor inventory/shapes, IDs, special tokens and template serialization.'],
 ['Operator', 'Projection, normalization, position transform, attention and selection.'],
 ['Layer/model', 'Intermediate outputs or logits for known inputs and positions.'],
 ['Stateful execution', 'Whole versus split prefill; cached versus uncached; resets and retries.'],
 ['Generation', 'Greedy IDs, stopping and Unicode streaming on pinned prompts.'],
], [1.65, 4.95])
p('A common tolerance check is |actual − reference| ≤ atol + rtol × |reference|. Absolute tolerance helps near zero; relative tolerance scales with magnitude. Choose both from expected precision/error behavior, not by repeatedly relaxing them until tests pass. Handle NaN/infinity explicitly rather than allowing them to disappear into aggregate statistics.')
p('For an optimized quantized projection, compare against a CPU calculation using the same reconstructed weights. For model-quality impact, compare with original weights separately. A higher-precision reference accumulator can avoid mistaking long serial FP32 rounding for a GPU bug, while still preserving strict test tolerances.')
h('Test the awkward cases')
p('Use zero/single/tail dimensions, maximum context boundaries, odd tile sizes, tied logits, extreme values and malformed artifacts. Test two independent sessions and reset/reuse. Inject failures after partial work and retry. Check that changing a prefix invalidates incompatible cached state and that unsupported configuration fails clearly.')
note('Strong evidence, honest scope', 'Passing unit tests establishes the tested behavior, not universal checkpoint parity or task quality. Keep an explicit list of untested backends, models and numerical policies.')

page(31, 'Optimization', 'Model quality is a separate engineering target', 'you can evaluate useful answers without confusing speed with capability.')
p('The runtime can execute a model correctly while the model gives a wrong answer. Conversely, a lossy approximation may generate plausible text but degrade important tasks. Quality evaluation measures what users need: factual answers, code correctness, multilingual behavior, extraction, structured output or long-context retrieval.')
p('For language modeling, cross-entropy measures the negative log-probability assigned to the observed next token. Perplexity is exp(mean cross-entropy) when natural logarithms are used. Lower is better on the same tokenized evaluation distribution. Scores across different tokenizers/datasets are not automatically comparable, and low perplexity does not prove safe or factual conversation.')
h('A small, useful evaluation set')
p('Build examples that represent your real use: easy cases, difficult cases, long inputs and failure cases. Specify success before seeing outputs. For code, run tests in a sandbox. For extraction, check fields and values. For open-ended explanations, use a documented rubric and human review rather than counting confident language as correctness.')
table(['Question', 'Evidence to retain'], [
 ['Did compression hurt my task?', 'Matched baseline/candidate scores and examples of regressions.'],
 ['Can longer context be trusted?', 'Tests at several lengths, with relevant facts at different positions.'],
 ['Is the output machine-usable?', 'Schema validation plus checks that field values are right.'],
 ['Is a judge trustworthy?', 'Calibration against human decisions, judge/model/version and prompt.'],
], [2.45, 4.15])
p('Temperature, templates and system instructions affect quality, so fix them for controlled comparisons. Do not use evaluation cases as repeated tuning data and then describe the final score as unbiased. Automated model judges have biases; one judgment is not ground truth. Include failure rates and uncertainty, not just averages.')
note('Important distinction', 'Grammar-constrained generation can guarantee some output syntax under supported constraints. It does not guarantee correct content. A numerically exact execution path also does not guarantee truthful answers.')

page(32, 'Production serving', 'Latency, throughput and user experience', 'you can define the metrics before comparing systems.')
p('Latency is how long a user waits. Throughput is how much useful work the system completes per unit time. Increasing batch size can raise aggregate throughput while increasing individual waiting time. Production engineering chooses a useful trade-off rather than maximizing one headline number.')
table(['Metric', 'Meaning'], [
 ['TTFT: time to first token', 'Time from a defined request boundary to the first streamed token.'],
 ['Inter-token latency (ITL)', 'Gap between successive output-token arrivals; describe chunking.'],
 ['End-to-end latency', 'Request start to completion, including relevant queues/network.'],
 ['Aggregate throughput', 'Total tokens or requests across users per second.'],
 ['Goodput', 'Work completed while meeting defined latency/quality targets.'],
], [2.45, 4.15])
p('Imagine 200 ms in a queue, 300 ms processing the prompt and 20 ms selecting/transporting the first token. TTFT is about 520 ms for that boundary. If 49 later tokens arrive 40 ms apart, completion is roughly 520 + 49×40 = 2480 ms. A 25 tok/s decode pace alone hides the initial wait. This example assumes simple one-token streaming and omits other effects.')
p('p50 is the median. p95 means 95% of the measured observations are at or below that value; it exposes a slower tail. Specify the population: per-request TTFT and per-token gaps are different distributions. Use enough observations for meaningful tail estimates, and include errors/timeouts rather than reporting only successful requests.')
h('Describe the workload')
p('Input/output length distributions, number of users, arrival pattern, template, caching policy and output quality matter. A fixed number of clients waiting for replies behaves differently from independent timed arrivals. A saturated benchmark is useful for capacity, but not a promise that interactive users see the same latency.')
note('Useful service target', 'Define a service-level objective (SLO), such as a TTFT and output-gap target for an explicit workload/error budget. Then optimize throughput subject to that target, rather than allowing queues to grow without bound.')

page(33, 'Production serving', 'Queues and continuous batching', 'you understand how many requests can share model work safely.')
p('A scheduler decides which requests run and when. Ordinary fixed batching collects a group and may keep that group until it completes. Different output lengths waste slots as short requests finish. Continuous batching can change membership at scheduling boundaries, replacing finished requests while others continue.')
fig('batch-v2', 'A batch slot is scheduled work, not permission to reuse another request’s cache.')
p('Different requests reuse the same model weights, potentially improving arithmetic intensity. Each still has independent token history, positions, stopping policy and cache mapping. A scheduler must budget active KV/workspace and respect model/kernel limits. More admitted requests can improve throughput until contention or memory pressure hurts service.')
p('Long prefills can block decode work if the engine processes them in large indivisible chunks. Chunked prefill divides prompt work into smaller scheduling pieces. It can improve output smoothness and fairness, at the cost of extra coordination and possibly different kernel efficiency. Decode-priority policies can help active users but starve newly arriving prompts if designed carelessly.')
h('Admission control is part of performance')
p('Admission control decides whether to run, queue or reject work within bounded capacity. Without it, a queue can keep growing after the service is saturated. For a stable system, Little’s law relates average in-flight work L, arrival rate λ and average time W: L = λW. At 5 requests/second and 2 seconds average time, approximately 10 requests are in flight, counting the same system boundary.')
note('Single-user speed is not serving capacity', 'A runtime with fast one-token decode may lack batching, isolation or queue management. You cannot infer multi-user service behavior from one CLI benchmark.')

page(34, 'Production serving', 'Paged KV and memory allocation', 'you understand the problem PagedAttention addresses.')
p('A naive serving system may reserve a large contiguous KV region for every request. Actual lengths are uncertain, so some reserved space is unused. Allocating different-size regions also creates fragmentation: enough total free memory can remain while no suitable contiguous region exists.')
fig('pages-v2', 'A mapping table connects each sequence’s logical positions to physical KV blocks.')
p('Paged KV divides cache storage into fixed-size token blocks. A request receives more blocks as it grows, and a block table tells attention where to read them. Logical sequence order is preserved even if the blocks are physically scattered. Freed blocks return to a pool for new requests.')
h('A small allocation example')
p('With 16 token positions per block, a 35-token sequence needs three blocks: space for 48 positions, with 13 unused in the final block. A 16-token sequence needs one block. Smaller blocks reduce last-block waste but increase mapping/management overhead. This counts positions; actual bytes per block depend on layers, KV heads, head width and dtype.')
p('PagedAttention refers to an attention execution approach aware of that block mapping. Paging can improve allocation efficiency and enable higher concurrency; it does not eliminate the bytes needed for actual live KV. It also is not automatically operating-system disk swapping. Some systems separately support KV transfer/offload, which has its own costs.')
p('Blocks can sometimes be shared for identical prefixes. Shared ownership needs reference counts or equivalent lifetime tracking, and copy-on-write when a mutable block would otherwise affect another request. Isolation failures here can expose context across users. Allocation, lookup and attention must agree about valid logical length.')
note('Read the original explanation', 'The vLLM PagedAttention article in section 43 explains this design historically. Treat its benchmark numbers as results for that article’s workload, not a guaranteed result for your laptop or every current vLLM release.')

page(35, 'Production serving', 'Prefix caching and conversation state', 'you can decide when cached numerical state is reusable.')
p('Prefix caching reuses processed KV for a beginning of an input that matches a cached beginning exactly under compatible model settings. A common system prompt may therefore reduce repeated prefill. Merely containing the same words later in a prompt does not qualify: positions and preceding context change the representations.')
code('''
    cached IDs:  [system …, user A …, assistant B …]
    next IDs:    [system …, user A …, assistant B …, user C …]
    reusable:    [exact matching prefix                      ]
    new prefill:                                             [user C …]
''', 'Conceptual cross-turn reuse — the tokenizer/template must preserve the same prefix')
p('A cache identity needs the model/checkpoint and relevant execution settings, plus token IDs and position semantics. Adapters or weight changes can invalidate it. A newly inserted system message, changed chat delimiter or retokenized boundary can change the prefix. Never infer reuse solely from a human-visible transcript.')
h('Three kinds of “memory”')
table(['Memory', 'What it stores'], [
 ['Conversation transcript', 'Text/messages the application may serialize again.'],
 ['KV cache', 'Layer-specific numerical attention state for an exact prefix.'],
 ['Retrieval store', 'Documents/embeddings searched to construct new context.'],
], [2.1, 4.5])
p('A retrieval-augmented application, or RAG, inserts selected external information into the prompt. That is different from KV reuse. Summarizing old turns changes the token prefix and may change facts; it is an application-level context policy, not a numerically exact cache compression method.')
p('Caches need eviction policies, memory bounds and hit-rate measurement. Long-lived cache can crowd out new requests. Cross-user sharing can create privacy/timing concerns even when the numerical state is correct; scope it to an appropriate trust boundary. Measure actual saved prompt work, not just a count of lookup hits.')
note('Current Infen boundary', 'Its chat flow resets logical KV visibility and prefills serialized history each turn. It has within-generation caching, not implemented cross-turn prefix reuse. This guide’s production features are learning topics, not claims that the project already contains them.')

page(36, 'Production serving', 'From engine to API: streaming and failure', 'you can describe the service around the numerical runtime.')
p('An HTTP endpoint validates inputs, applies limits, authenticates users, queues work, owns request state and transports results. The engine needs a clear scheduling/cancellation contract that preserves correct state; exposing generate() alone is insufficient.')
fig('serving', 'The service boundary introduces work that a local numerical engine does not automatically provide.')
h('Define the request contract')
p('Specify model identity, input messages/text, supported sampling controls, input/output budgets and stop behavior. Reject unsupported settings explicitly. “OpenAI-compatible” often means an API shape, not complete behavioral equivalence. Document what is implemented instead of silently ignoring fields.')
p('Streaming may use server-sent events (SSE) or another protocol. A chunk can contain part of a decoded token, multiple tokens or metadata; it is not guaranteed to match a word. Preserve Unicode decoding and event framing. Report why generation ended: stop, length, cancellation or error.')
p('Backpressure occurs when a client cannot consume output quickly enough. Bound its output queue; do not let a slow socket retain unlimited data and GPU state. Propagate disconnects and timeouts to the scheduler. Cancellation may need to wait until a safe device-work boundary, but the abandoned request should stop consuming future scheduling slots.')
p('A failure before output may be retryable under a documented policy; after partial streaming, retries can duplicate text/work. Request IDs correlate attempts but do not make stateful generation repeatable. Release resources on every completion path.')
note('What to build first', 'For a learning server: bounded requests, one safe engine worker, explicit limits, cancellation and metrics. Add concurrency only after proving isolated state. Production batching is a separate scheduling project, not a web-framework checkbox.')

page(37, 'Production serving', 'Reliability, observability and deployment', 'you know what to monitor besides tokens per second.')
p('Reliability means predictable behavior under success, overload and failure. Observability means enough measurements and context to understand that behavior. A service can report healthy while taking minutes to answer; conversely, a temporary overload need not imply the model process is broken.')
table(['Observe', 'Why it matters'], [
 ['Queue depth/wait and active requests', 'Detect saturation and unfair scheduling.'],
 ['TTFT, output gaps, completion latency', 'Connect execution to user experience.'],
 ['Allocated/free KV blocks and memory peaks', 'Predict capacity exhaustion and fragmentation.'],
 ['Errors, cancellations, timeouts and restarts', 'Expose hidden failures and wasted work.'],
 ['Cache hits and speculative acceptance', 'Explain workload-dependent optimization value.'],
], [3.0, 3.6])
p('A readiness check should confirm the intended model/backend is loaded and able to accept work within policy. A liveness check should detect a stuck process without causing restart loops during legitimate loading. Keep startup, shader compilation and warmed request performance distinct. During shutdown, stop new admissions and drain/cancel active work safely.')
p('Out-of-memory failures can arise during prefill workspace growth even when idle memory looked comfortable. Bound prompt/output sizes, reserve headroom and monitor peak allocations. A device-loss error may require rebuilding the device and model resources; continuing with half-valid state is not a recovery plan.')
h('Reproducibility and upgrades')
p('Record checkpoint hashes/revisions, configuration, tokenizer/template identity, dependency lockfiles, driver/backend and numerical policy. Re-run correctness and representative load tests after upgrades. A canary rollout sends limited traffic to a new version; keep rollback possible without silently mixing cache generated by different weights.')
note('Privacy-conscious debugging', 'Log request IDs, timings and configuration without storing private prompts by default. Redact sensitive content and set retention limits. More logs are not useful if they leak user data or overwhelm the signal you need.')

page(38, 'Production serving', 'Safety, cost and a deployment checklist', 'you can decide what is appropriate to expose beyond your laptop.')
p('A model runtime is not an authorization system. Model output is untrusted text. If an application lets it call tools or produce code, those actions need independent validation, permissions and sandboxing. Prompt injection is an attempt to make untrusted content alter intended behavior; a system prompt alone is not a complete defense.')
p('Running locally can keep requests on your device, but inspect the complete application: downloads, telemetry, logs and external tools may still communicate elsewhere. Verify checkpoint sources and hashes, avoid unnecessary arbitrary-code loading, and review model licenses separately from the runtime’s software license. “Free to download” does not settle every usage condition.')
h('Cost is not only the GPU price')
p('A useful efficiency metric is cost per successful request that meets its quality and latency target. Include hosting/electricity, idle capacity, engineering time, retries and failures. A cheaper model that needs many retries can be less economical. A higher throughput number is not an improvement if output quality falls below requirements.')
bullets(['Before exposing a service: authenticate where needed; bind/network it intentionally; enforce bounded input, output, queue and concurrency limits.',
 'Before trusting outputs: evaluate tasks; validate schemas/content; sandbox code/tools; keep humans in the loop for consequential decisions.',
 'Before claiming performance: fix workload and numerical settings; collect repeated latency/throughput/memory results, including errors.',
 'Before upgrading: pin artifacts; test compatibility; invalidate incompatible caches; keep a recoverable prior deployment.'])
p('A laptop is an excellent learning environment, not evidence of production-scale readiness. You can study queues and APIs with a small model and simulated workloads. You do not need a giant model to learn disciplined state ownership, measurement and service design.')
note('Keep scope honest', 'Infen’s present library/CLI/chat functionality is a valid engineering case study. An HTTP service, continuous batching, paged KV and offloading would be additional implementations, not documentation-only switches.')

page(39, 'Independent learning', 'Your first four hands-on experiments', 'you can turn concepts into observable evidence without a big GPU setup.')
p('The runnable Python snippets in this guide need only the standard library. Save a snippet in a file such as toy.py and run python .\\toy.py in PowerShell. Use a separate learning folder. The snippets demonstrate mathematics and measurement; they are not replacements for a checkpoint-compatible inference engine.')
table(['Experiment', 'What to do', 'Evidence to produce'], [
 ['1. Projections and shapes', 'Run section 6; add three input rows and a bias. Test a dimension mismatch.', 'Hand-computed output, tensor shapes and a clear mismatch error.'],
 ['2. Attention and causality', 'Run section 10. Add a third position and compute each query using only its allowed prefix.', 'Scores/probabilities/output; show that later input cannot change an earlier causal output.'],
 ['3. KV memory budget', 'Modify section 16 for context 512/2048/4096, one/four sequences and FP32/BF16 KV.', 'A labelled memory table; explain which assumptions changed.'],
 ['4. Quantization error', 'Run section 26, then insert an outlier. Compare one global scale with separate group scales.', 'Codes, reconstructed values and errors; explain the metadata trade-off.'],
], [1.45, 2.7, 2.45])
h('Two extension projects when the foundations are clear')
p('Build a tiny one-layer causal attention reference with fixed toy weights. Compare recomputing all prefix K/V with appending one new K/V at a time. Assert that last-position outputs agree within a justified tolerance. This tests the caching idea, not full transformer compatibility. Add wrong positions deliberately and observe the failure.')
p('Then use a mature runtime and a small supported checkpoint for one controlled inference benchmark. Fix tokenization/template, generation policy and lengths; separate loading, first token and subsequent pace. Record both outputs and peak memory. Do not introduce quantization, speculation and a server simultaneously.')
note('Deliverable habit', 'For every experiment, keep one short note: hypothesis, input/settings, reference, observed result and limitation. If you cannot explain why the result changed, you have found the next thing to study.')

page(40, 'Independent learning', 'Choose a stack for the question you are asking', 'you can learn outside Infen without chasing every tool at once.')
p('There is no single best inference stack for every model, machine and objective. Choose the simplest one that lets you inspect the concept you are studying. Confirm current architecture, format, device, driver and operating-system support before spending time on installation.')
table(['Goal', 'Useful kind of tool', 'What to learn'], [
 ['Readable model experiments', 'PyTorch + Transformers', 'Tensors, forward passes, tokenization, logits and cache behavior.'],
 ['Practical local execution', 'A supported llama.cpp/GGUF workflow', 'Memory/precision choices and CPU/GPU placement where available.'],
 ['Multi-user serving', 'vLLM, SGLang or another supported serving stack', 'Scheduling, paging, load tests and service metrics.'],
 ['GPU-kernel development', 'CUDA, Triton or a supported portable compute backend', 'Indexing, memory traffic, synchronization and profiling.'],
 ['Runtime implementation', 'A small engine such as Infen', 'Loader contracts, resource lifetimes and numerical validation.'],
], [1.5, 2.35, 2.75])
p('Do not assume a CUDA-centric serving tutorial will run natively on Windows or support every small NVIDIA GPU/quantization kernel. Some workflows require a documented Linux/WSL environment; exact support is version-specific. Your current Vulkan engine is a different path. Following a CUDA lesson does not convert its WGSL shaders into CUDA kernels.')
h('A six-question selection checklist')
bullets(['Does it support the exact model architecture and artifact format?',
 'Does the chosen backend support my device, operating system and numerical format?',
 'Do weights, KV and peak workspace fit with headroom?',
 'Can I measure and validate the behavior I want to study?',
 'Am I optimizing one user, aggregate serving load, portability or development clarity?',
 'Can I pin versions and reproduce a minimal example before adding complexity?'])
note('Avoid tool hopping', 'Stay with one working stack long enough to explain a full request and one measured bottleneck. Transfer the concept to another stack afterward; that is independence, not memorizing one library’s commands.')

page(41, 'Optional case study', 'Where Infen fits into the bigger picture', 'you can describe the local project accurately, including its limits.')
p('Infen is a Rust inference library with generation and chat interfaces. Pinned Qwen3-0.6B remains the default; Qwen3-1.7B has now loaded and generated locally. The GPU path uses wgpu/Vulkan and WGSL kernels. Packed BF16 weights are read for FP32 arithmetic, and KV is FP32. This is not CUDA/Tensor Core execution or GGUF loading.')
table(['General concept', 'Current local evidence'], [
 ['Load and validate', 'Configuration, tokenizer, safetensors inventory and supported weight preparation.'],
 ['Incremental generation', 'Prefill, one-token decode, bounded session state and within-generation KV.'],
 ['Optimization experiment', 'Four-row vocabulary-head workgroups and read-only weight binding.'],
 ['Validation', '254 regular tests and ten RTX 3050 GPU tests passed after shard support; earlier pinned tokenizer validation also passed.'],
 ['Boundary', 'No HTTP API, continuous batching, paged KV or CPU/GPU offloading implementation.'],
], [1.65, 4.95])
p('The matched local BF16 experiment measured decode rising from 27.800 to 28.455 tok/s, about 2.4%, with identical output IDs. A representative chat run measured 27.062 tok/s. These are specific local measurements, not promises for longer prompts, another GPU or every task. Speculation remained optional because results varied by workload and run conditions.')
p('The loader now validates single-file or indexed sharded checkpoints. The 1.7B BF16 run at context 2048 sampled 4925MiB whole-device usage out of 6144MiB, including other applications/driver memory. Its fixed-length benchmark median was 11.967 tok/s versus 27.827 for 0.6B; 1.7B trials varied from 9.356 to 14.574. These are local, not guaranteed rates. Qwen3-4B-Instruct-2507 Q8 remains untested and needs template/quality/memory validation; untied output heads remain unsupported.')
p('The 128-token reply cap was an initial testing choice, not a hard GPU/model limit. For short coding answers, try 512 while keeping context 2048 and checking the finish reason. Current chat uses non-thinking formatting and greedy selection; the model card’s richer sampling/reasoning recommendations are not implemented options. See docs/qwen3-1.7b-results.md for measurement limitations.')
note('Present it honestly', 'You downloaded the original repository and studied/modified it locally. Attribute that source. Separate original design, your verified changes, measured results and proposed features. Detailed setup and folder responsibilities are a later walkthrough, not prerequisites for understanding this course.')

page(42, 'Free study path', 'Videos and articles: start here, in order', 'you have a manageable beginner route and a task after each resource.')
p('These resources are free to read/watch; optional cloud execution is not required and may have separate limits or costs. Links are clickable. Use the exact lesson names instead of watching an entire channel randomly. The order below moves from pictures to code to inference.')
link('1. Jay Alammar — The Illustrated Transformer', 'https://jalammar.github.io/illustrated-transformer/', 'Article • Start here for diagrams of attention and the original encoder–decoder design. After reading, redraw Q/K/V and explain which parts differ in a decoder-only chat model. Connect it to sections 9–11.')
link('2. Andrej Karpathy — Neural Networks: Zero to Hero', 'https://karpathy.ai/zero-to-hero.html', 'Video course • Begin with Building makemore for language-model basics; use micrograd if neural-network fundamentals need refreshing. These include training, so focus on understanding the forward function and learned weights rather than trying to train a useful large model.')
link('3. Karpathy — Let’s build GPT, from scratch, in code', 'https://www.youtube.com/watch?v=kCc8FmEb1nY', 'Video • After tensors/attention make sense, follow the forward path: embeddings → blocks → logits. Explain the shapes. The educational model is not a production serving engine; its clarity is the benefit.')
link('4. Karpathy — Let’s build the GPT Tokenizer', 'https://www.youtube.com/watch?v=zduSFxRajkE', 'Video • Learn why token counts, byte boundaries and special tokens matter. Produce a small table of differently formatted text and its token counts. Relate that behavior to sections 7–8.')
link('5. Hugging Face — LLM Course', 'https://huggingface.co/learn/llm-course/chapter1/1', 'Written course • Start with chapters 1–2, then the tokenizer material when needed. Practice loading a compatible tokenizer/config and inspecting shapes. Training chapters are optional for your first inference-engineering pass.')
link('6. Hugging Face — How caching works', 'https://huggingface.co/docs/transformers/en/cache_explanation', 'Documentation • Read after sections 14–16. Draw one incremental attention step and derive the KV budget yourself. Follow current version-specific APIs only after the concept is clear.')
note('Checkpoint before moving on', 'You should be able to explain one token’s journey and why caching works without looking at the article. If not, repeat one toy example; adding advanced videos will not fix a missing foundation.')

page(43, 'Free study path', 'Next: optimization and systems engineering', 'you know what to study after the model foundations, and what to skip for now.')
link('7. Hugging Face — Optimizing your LLM in production', 'https://huggingface.co/blog/optimize-llm', 'Article, 2023 • A bridge into memory, quantization, KV and efficient attention. Read for the ideas; check current docs before using code. Create a budget and identify one bottleneck as in sections 16–25.')
link('8. GPU MODE — YouTube lectures and indexed material', 'https://github.com/gpu-mode/lectures', 'Videos + notes • Start with lectures 3 (Getting Started With CUDA), 4 (Compute and Memory Architecture), then 9 (Reductions). Later: 12 (Flash Attention), 18 (Fused Kernels) and 22 (Speculative Decoding). Work one small kernel exercise before adding another lecture.')
link('9. vLLM — Easy, Fast, and Cheap Serving with PagedAttention', 'https://blog.vllm.ai/2023/06/20/vllm.html', 'Article, 2023 • Read after sections 32–35. Draw a three-block logical-to-physical mapping and explain how it differs from offloading. Historical benchmark gains are not universal current-platform promises.')
link('10. Stanford CS336 — Language Modeling from Scratch', 'https://stanford-cs336.github.io/spring2025/', 'Archived 2025 course • A deeper route once you are comfortable coding tensors. Prioritize the systems/GPU/parallelism material relevant to your experiments. Assignments are demanding; do not make full-course completion a prerequisite for your first local benchmark.')
link('11. PyTorch — Introduction to torch.compile', 'https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html', 'Tutorial • Connect to section 24. Identify cold compile cost, warmed performance and graph breaks. Check the documented platform/compiler requirements before running it.')
link('12. Hugging Face — Quantization overview', 'https://huggingface.co/docs/transformers/en/quantization/overview', 'Documentation • Compare method/backend requirements after sections 26–27. Choose a supported format, then measure memory, speed and task quality separately.')
link('Optional first paper — FlashAttention', 'https://arxiv.org/abs/2205.14135', 'Paper, 2022 • Read its abstract/figures after section 23; focus on I/O and tiling before proofs. End each theme—model, execution, optimization, serving—with one reproducible experiment, not a viewing streak. Move at your own pace.')
link('13. Hugging Face PEFT — LoRA', 'https://huggingface.co/docs/peft/main/en/conceptual_guides/lora', 'Documentation • After section 27, explain which weights remain frozen and how merged versus separate adapters affect inference.')
link('14. Sentence Transformers — Retrieve & Re-Rank', 'https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html', 'Tutorial • After section 35, distinguish retrieval failures from generation failures. Inspect the selected evidence before judging an answer.')
link('15. Hugging Face — Tool use', 'https://huggingface.co/docs/transformers/en/chat_extras', 'Documentation • After section 36, trace proposed arguments → validation → execution → tool result → next model response. Do not execute untrusted calls blindly.')

page(44, 'Model behavior and compute budgets', 'Reasoning models and test-time compute', 'you can distinguish thinking text, training, search and inference cost.')
p('A reasoning model is usually post-trained to solve tasks using intermediate steps, checking and sometimes longer deliberation. It still performs numerical forward passes and predicts tokens; the label does not prove human-like understanding or an infallible solver. A base model, instruction model and reasoning model can share an architecture while differing in learned behavior and supported output format.')
h('Three different things people call “reasoning”')
p('Chain-of-thought is intermediate step-by-step text. A checkpoint may generate a dedicated reasoning block/field before its final answer; a service may expose, summarize or hide it. Separately, an application can generate several candidates, run tests or use a verifier to choose among them. The visible explanation need not faithfully describe every internal computation. Evaluate answers and verifiable steps rather than trusting a confident-looking trace.')
h('Spend more computation at inference, not more training')
p('Test-time compute means extra work while solving the current request. Longer sequential reasoning, parallel candidate generation, majority voting and search/verifier loops are examples. They can help difficult tasks but add latency, state and cost; easy questions may benefit little. Several candidates can share a prefix where supported, but each continuation needs its own logical state. More thinking can repeat an error, and a weak verifier can confidently select a wrong answer.')
h('Reasoning tokens can consume the answer budget')
p('Suppose a particular API caps total generated reasoning plus answer at 512 tokens. If 400 are spent on reasoning, at most 112 remain for the answer. With a cap of 128, the run may end before useful final text appears. This is an illustrative contract, not universal: some systems expose separate budgets or reasoning-effort levels. Inspect token accounting, finish reasons and parser behavior. Hidden output is not free computation; native reasoning tokens also usually occupy sequence/cache positions during that request.')
h('Modes and parsers must match the checkpoint')
p('Some Qwen3 variants use <think>…</think> boundaries and template-controlled thinking. A parser separates fields; it does not make the model reason or execute tools. Other checkpoints use different conventions or no switch. The Qwen3-1.7B model card advises against greedy decoding in thinking mode. Current Infen chat uses a non-thinking prefix and supports greedy selection only; typing /think is not a substitute for implementing the supported mode and sampler.')
link('Read next — official Qwen3-1.7B mode guidance', 'https://huggingface.co/Qwen/Qwen3-1.7B', 'Exercise: compare easy and difficult tasks with a supported runtime. Measure correctness, total work and time to visible answer; never claim that longer explanations alone prove better reasoning.')

page(45, 'Reference and readiness', 'A compact glossary and your next milestone', 'you can explain the main terms and decide what to build next.')
table(['Term', 'Plain-language meaning', 'Revisit'], [
 ['Checkpoint', 'Saved learned tensors and associated model metadata.', '8'],
 ['Activation', 'Intermediate numerical result, not a learned weight.', '3, 9'],
 ['Logit', 'Unnormalized score for a candidate token.', '12'],
 ['Prefill / decode', 'Process known prompt / process selected continuation incrementally.', '13–15'],
 ['KV cache', 'Reusable layer-specific keys and values for visible past positions.', '15–16'],
 ['Bandwidth / intensity', 'Bytes moved per second / arithmetic work per byte moved.', '17–18'],
 ['Kernel / fusion', 'Device program / combining work to avoid intermediate traffic.', '19, 22'],
 ['Quantization', 'Approximating values with a smaller set of stored levels.', '26–27'],
 ['Speculation', 'Cheap proposals verified by the target model.', '28'],
 ['Continuous batching', 'Changing active request membership between scheduled steps.', '33'],
 ['Paged KV', 'Logical token blocks mapped to pooled physical cache blocks.', '34'],
 ['TTFT / SLO', 'Wait for first token / explicit service performance objective.', '32'],
 ['Output / context cap', 'Maximum new generation / total supported token positions.', '13–16'],
 ['Reasoning / test-time compute', 'Intermediate solving behavior / extra inference-time work.', '44'],
 ['LoRA / distillation', 'Low-rank weight adaptation / training a student from a teacher.', '27'],
 ['RAG / tool calling', 'Retrieve prompt evidence / propose calls an application validates and executes.', '35–36'],
], [1.65, 4.25, .7])
h('Can you answer without looking?')
bullets(['Trace text → IDs → embeddings → attention/MLP → logits → selected ID → text.',
 'Derive weight and KV memory; explain why 32GB RAM is not extra fast VRAM.',
 'Explain why a compressed model can be slower, and design a fair speed/quality comparison.',
 'Separate within-request caching, prefix reuse and retrieval.',
 'Describe what a server needs beyond a correct one-user generation loop.'])
p('Also explain why a reply can be cut off, how reasoning can consume its budget, why valid JSON may be wrong, and how adapters, retrieval and tools differ from KV caching. Use the referenced sections to check your explanation.')
note('Your next milestone', 'Complete experiments 1–4, keep one reproducible benchmark and explain its limitations. Then trace your chosen runtime’s modules by responsibility—loader, model, execution, session and interface—before studying individual files. That is the next Infen walkthrough.')

output = ROOT / 'Infen-Inference-Engineering-Foundations.docx'
doc.save(output)
all_text = '\n'.join(node.text or '' for node in doc._element.iter(qn('w:t')))
word_count = len(re.findall(r'\S+', all_text))
(ROOT / '_source' / 'independent-guide-extracted-text.txt').write_text(all_text, encoding='utf-8')
(ROOT / '_source' / 'independent-expected-sections.txt').write_text(
    '\n'.join(f'{n:02d}  {title}' for n, title in titles), encoding='utf-8')
print('Saved:', output)
print('Words:', word_count)
print('Numbered chapters:', len(titles), '(plus cover)')
print('Inline diagrams:', len(doc.inline_shapes))
