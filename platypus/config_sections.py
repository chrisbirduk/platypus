"""Typed configuration sections for Platypus (grouped dataclasses backing Config)."""
from dataclasses import dataclass
from typing import Any, Tuple


@dataclass
class ModelConfig:
    """Model architecture, sequence mixer, embeddings, and structural capacity."""
    vocab: int = 256  # bigger base (diagnostic: capacity-starved)
    d_model: int = 384  # bigger base (diagnostic: capacity-starved)
    d_state: int = 384  # bigger base (diagnostic: capacity-starved)
    n_layers: int = 4  # bigger base (diagnostic: capacity-starved)
    d_state_max: int = 2048  # widening cap (raised: all domains incl. later ones get fresh room)
    widen_chunk: int = 64  # units added per widening
    widen_per_difficulty: int = 512  # units per unit of (difficulty - easiest)
    shared_head: bool = False  # one output head shared by all domains (instead of one per domain)
    logit_cap: float = 0.0  # ARCHITECTURE: >0 soft-caps every head's logits at +-logit_cap (cap*tanh(z/cap))
    gate_ln: bool = False  # ARCHITECTURE: the SSM output gate reads LayerNorm(x) instead of the raw residual x
    reserve_mult: int = 0  # 0 = off (growth as before); 16 = x16 state and MLP units allocated at init
    init_state_mult: float = 2.0  # initially active state units = d_state * this (2.0 ~ first-domain width of the growth runs)
    init_mlp_mult: float = 1.0  # initially active MLP units = 2*d_model * this
    mix_heads: int = 1  # MIXER: number of delta-rule heads (keys normalised per head; d_state split evenly)
    mix_head_dim: int = 0  # MIXER: >0 = head dimension cap instead of a fixed head count: each block uses the largest head dim <= this that
    head_dream_k: bool = False  # True: old heads (gradient only on dream steps; Adam skips them otherwise and cancels the x k weight) step k x
    mix_precond: float = 0.0  # >0: PRECONDITIONED DELTA RULE (diagonal RLS write, cf. OSDN 2026): each write uses the key rescaled per feature by
    mix_precond_chunk: int = 0  # >0: the preconditioner's statistics are updated once per block of this many positions (block c uses the keys of
    mix_precond_detach: bool = False  # True: no gradient through the preconditioner (D and the normaliser are statistics): a linear rescale of the keys
    mix_beta_tok: bool = False  # MIXER: per-token, per-head write strength beta_t = sigmoid(W_b h) (starts at the old constant)
    mix_conv: int = 0  # MIXER: >0 = short causal depthwise convolution of this width on keys/values(/queries)
    mix_query: bool = False  # MIXER: separate query projection (starts as a copy of the key projection); output read
    mix_query_chunk_mb: int = 1024  # 14 Dec (kra127 GPU OOM at visit 2): the query path solves T x T per batch row group of at most this many MB a tensor, ch
    mix_beta_max: float = 1.0  # REFLECTIONS: write strength beta_t = mix_beta_max * sigmoid(.); 2.0 lets I - beta k k^T reach a Householder
    mix_align: bool = False  # 29 Dec kra198 MIXER MODEL CHANGE (needs mix_query): PREFIX-ALIGNED WRITE - the memory stores (k_{t-1}, v_t) and is read 
    mix_dual: bool = False  # 29 Dec kra201 MODEL CHANGE: each delta-rule head writes a learned per-step mix of the same-step and the prefix-aligned k
    mix_dual_bias: float = 0.0  # kra201: starting gate bias (0 = half and half; large = same-step)
    mix_decay: bool = False  # MIXER: per-token, per-head DECAY (Gated DeltaNet): S_t = a_t S_{t-1} + beta_t (v_t - a_t S_{t-1} k_t) k_t^T,
    mix_decay_bias: float = -8.0  # log a_t = -softplus(W_a h + b); starts at a ~ 0.9997 (almost no forgetting inside a sequence)
    mix_chunk: int = 0  # >0: CHUNKED delta-rule solve (chunks of mix_chunk positions, state passed between chunks) instead of the full T x T
    mix_lowp: bool = False  # True (GPU, with mix_chunk): the chunked solve's two d x d-sized state products per chunk in bf16 on tensor cores; the
    mix_kernel: str = 'torch'  # 'fla' = Triton chunked Gated DeltaNet kernel (flash-linear-attention) for the delta-rule solve, via
    ngp_rows: int = 4096
    ngram_in_mult: float = 1.0  # learning-rate multiplier of the INPUT-side n-gram tables only (lazy optimiser), e.g. 0.1 = slow input features
    head_center: bool = False  # SOFTMAX SHIFT SYMMETRY: after every step each head's rows (and bias) are centred (adding a vector to every row
    pu_k_base: int = 0  # >0 (with pu_k > pu_k_base): SURPRISE-TRIGGERED GROWTH (neurogenesis): every domain starts with pu_k_base private units;
    mix_qblk: int = 0  # kra179b BLOCKED QUERY PATH: with mix_query the delta blocks ran the full T x T fp32 solve (the start-up timing only time
    pu_cons_steps: int = 0  # cg19 (1) PRIVATE-INTO-SHARED CONSOLIDATION after every closed-loop visit: this many offline steps in which a
    pu_cons_lr: float = 0.3  # lr multiplier (plain Adam over the blocks' shared weights, fresh per phase)
    pu_cons_rows: int = 16  # rows per step
    pu_cons_anchor: float = 0.25  # share of rows from OLD domains' kept verified windows, taught to keep the frozen copy's output (interleaving)
    pu_cons_retire: float = 0.25  # cg19 (3) TRACE-LEVEL RETIREMENT: a window is retired (not kept) once its KL with the private units off falls below
    pu_cons_cap: int = 0  # cg19 (3) CAPACITY CAP: >0 = each domain keeps at most this many verified windows (weakest-first eviction:
    pu_cons_eval: int = 4  # held-out batches per domain for the phase's before/after diagnostics
    film_k: int = 0  # >0: SIMILARITY-SHAPED FiLM CONTROLLER (needs pu_k > 0 for the row tags): each domain has a code e_d (film_k numbers);
    film_aff: bool = True  # a NEW domain's code starts as the affinity-weighted mix of the old codes (softmax(-bits / film_tau) of the old heads on
    film_tau: float = 0.25  # its first batch) - related domains start with shared modulation; False: random code (control)
    pu_dream_grad: bool = False  # True = the old behaviour (dream rows train their domain's private trunk units through every dream-row loss, BORROWING
    pu_k: int = 0  # >0: PRIVATE TRUNK UNITS - every block gets pu_k extra MLP units per domain, used only by that domain's rows (dreams by
    inh_rank: int = 0  # >0: LEARNED INHIBITORY GATES on every block's MLP hidden units: inhibition i = sigmoid(c + (LN x) A B) (rank inh_rank,
    cgate: float = 0.0  # >0: CONFLICT-DRIVEN, CONTEXT-KEYED GATES on every block's MLP hidden units. Each domain owns a gate vector (keyed by the
    xdg: float = 0.0  # >0: CONTEXT-DEPENDENT GATING (Masse et al. 2018) - each domain uses a fixed random subset (keep share xdg) of every
    side_w: int = 0  # >0: LADDER SIDE NETWORK of width side_w, switched on when the trunk freezes (freeze_bottom/freeze_after): it reads
    side_dream: bool = True  # False: dream rows' side contribution is detached (no dream protection of the side network)
    fcp_tables: int = 0  # >0: FEATURE-CODED PRIVATE TABLES - fcp_tables per-domain tables of 2^fcp_bits rows, indexed by the signs of fixed random
    mix_window: int = 0  # SPEED A1 - WINDOWED WY SOLVE: >0 = each output reads only the previous >= mix_window positions (overlapping
    ngram_emb: Tuple[Any, ...] = ()  # C1 - HASHED BYTE N-GRAM EMBEDDINGS, e.g. (2,3,4): one table per n (ngram_size rows, zero-initialised, sparse
    ngram_size: int = 8192  # updates); teachers hold a frozen copy per visit (drift is protected by the KL / dreams); an int or one per order
    ngram_hashes: int = 1  # hashes per order (rows summed, as a Bloom / count-min embedding): fewer harmful collisions
    ngram_sparse: bool = False  # LAZY (sparse) Adam for the n-gram tables: only rows used in the step move (no momentum drift of unused rows,
    ngram_protect: float = 0.0  # FREQUENCY-BASED ROW PROTECTION: a row's step x 1/(1 + ngram_protect x u/mean u), u = its accumulated usage
    ngram_opt: str = 'adam'  # table optimiser with ngram_sparse: 'adam' (lazy Adam) or 'count' (OPTIMISER-FREE COUNTING RULE: each used
    ngram_count_n0: float = 50.0  # uses before the counting rule's rate starts to fall
    ngram_count_p: float = 0.5  # decay exponent (1 = running mean, 0.5 = AdaGrad-like)
    ngram_count: Tuple[Any, ...] = ()  # NON-BACKPROP COUNT PREDICTOR, e.g. (1,2,3,4): next-byte counts after the last L bytes (count-min sketches,
    ngram_count_rows: int = 65536  # rows per sketch for L >= 2
    ngram_count_hashes: int = 2  # sketches per order for L >= 3 (count-min: the minimum over them)
    ngram_count_D: float = 0.75  # absolute discount
    ngram_lr_mult: float = 1.0  # learning-rate multiplier for the LAZY optimiser (lazy Adam's per-row bias correction gives a rarely used row
    pos_emb: bool = True  # False: no learned position embedding (zeroed and frozen; the n-gram tables and the recurrence carry position)
    lattn_blocks: Tuple[Any, ...] = ()  # C2 - SLIDING-WINDOW ATTENTION mixer in these blocks: softmax over the previous lattn_window positions of
    lattn_window: int = 32  # scale x cos(k_t, k_j) + a learned relative-position bias per head, plus a null slot (can read nothing)
    lattn_query: int = 0  # 3 Dec kra70 HYBRID TRUNK: 1 = a SEPARATE query projection in the attention blocks (starts as a copy of
    parallel_block: bool = False  # C3 - PARALLEL BLOCKS: the MLP reads the block input (its own LayerNorm) instead of the mixer's output
    mix_local_blocks: Tuple[Any, ...] = ()  # 6. LOCAL FILTER BLOCKS: in these blocks the delta-rule memory (whose beta collapses to ~0.01 in block 0) is replaced
    mix_local_width: int = 8  # by a causal depthwise filter over the previous mix_local_width values (no key projection, no solve)
    block_extra: Any = None  # CAPACITY: per-block extra width as a fraction of the base state/MLP units, e.g. (0,0,0,0.5)
    block_extra_mode: str = 'start'  # 'start' = active from initialisation (a wider block); 'fresh' = held in reserve and an equal
    min_eligible: float = 0.15  # grow if fraction of eligible units falls below this
    min_fresh: int = 128  # every domain gets this many fresh units (later domains don't overwrite earlier)
    seq_len: int = 256


@dataclass
class OptimConfig:
    """Optimization, training schedule, curvature/EWC protection, and write gating."""
    lock_after_domains: int = 2  # accumulate distinctness reference over this many domains (prose cluster) before locking
    seed: int = 0  # set per run by the driver at the bottom
    threshold_mode: str = 'relative'  # 'layer' = drive vs layer mean (v2); 'relative' = drive vs the unit's own typical drive
    channel_thresholds: bool = False  # B/C: thresholds on every d_model channel too (embeddings, pos, LayerNorms, residual writes)
    route_mode: str = 'forward'  # 'forward' (B), 'write' (write-only routing), 'none' (no distinctness routing)
    route_writes: bool = False  # derived from route_mode in run()
    gate_mode: str = 'threshold'  # 'threshold' = independent per-unit sigmoid (B); 'competitive' = impedance competition
    write_budget: float = 0.2  # competitive: fraction of units (per layer) written each step - the lowest-impedance path
    comp_temp: float = 0.05  # softness of the budget cutoff
    comp_floor: float = 0.0  # write for units outside the budget (0 = eliminated)
    unit_budget: Any = None  # competitive budget for state/MLP units (None -> write_budget)
    channel_budget: Any = None  # competitive budget for channels/embeddings (None -> write_budget)
    channel_gate_mode: Any = None  # 'threshold' or 'competitive' for channels/embeddings (None -> gate_mode)
    route_width: float = 0.1  # write-route selectivity: exp(-(distinct-affinity)^2/width)
    hebb_rate: float = 0.01  # affinity drift toward the distinctness of content that drives each unit
    drive_ema: float = 0.99  # smoothing for each unit's typical drive (relative mode)
    drive_ref: str = 'ema'  # SIGNAL 1: 'ema' (D) | 'slow' | 'max' | 'peak'
    drive_slow: float = 0.9995  # slow EMA of raw drive ('slow'/'max')
    peak_decay: float = 0.9998  # decay of the running peak of the fast EMA ('peak')
    use_sens: bool = False  # SIGNAL 2: loss sensitivity on earlier domains raises thresholds
    sens_alpha: float = 1.0  # weight of sensitivity relative to usage importance
    theta_dist: str = 'uniform'  # base impedance distribution: 'uniform' | 'lognormal' | 'bimodal' | 'constant'
    theta_sigma: float = 0.5  # lognormal spread
    theta_reserve: float = 0.3  # bimodal: fraction of hard-to-write reserve neurons
    emb_thresholds: bool = True  # gate embedding/position columns (with channel_thresholds)
    imp_transform: str = 'relu'  # 'relu' (D) | 'raw' | 'sqrt' | 'log' | 'rank'
    imp_top: float = 0.2  # 'rank': fraction of neurons made important per domain
    imp_decay: float = 1.0  # importance kept per domain end (1 = permanent)
    imp_revisit: Any = None  # REVISIT-AWARE WRITE GATES (repeated passes): None = importance and sensitivity add up per VISIT (a revisited
    imp_combine: str = 'sum'  # how the domains' importances combine: 'sum' = add up per visit (original); 'max' = each domain keeps ONE
    imp_recency_tau: float = 0.0  # with imp_combine='max': RECENCY - a domain's protection is weighted c + (1-c) exp(-age/tau), age = visits
    imp_recency_floor: float = 0.5  # since it was last trained (0 = the very next visit): fresh writes fully protected, consolidated ones at c
    imp_floor: float = 0.0  # GUARANTEED PLASTICITY: in every group the least-important imp_floor share of neurons gate as if fresh
    imp_online_every: int = 0  # >0: grow importance DURING a domain every N steps
    orth_gate: bool = False  # ORTHOGONAL-GATED UPDATE: threshold gates only the in-old-subspace part of writes
    og_energy: float = 0.5  # old-subspace energy protected (0.5 = the dominant shared directions)
    og_in: float = 0.0  # in-subspace part written at gate*og_in (0 = removed, 1 = gated as usual)
    og_orth: str = 'gate'  # orthogonal part: 'gate' (usual threshold gate) or a fixed strength (1.0 = free)
    og_orth_boost: float = 1.0  # orthogonal part written at min(gate*boost, 1)
    og_common: float = 1.0  # extra write scale for common-mode params (biases, LayerNorm, beta) once old domains exist
    og_common_always: bool = False  # apply the common-mode scale even without orthogonal gating
    gate_start_domain: int = 0  # no write gating before this domain index (1 = first domain ungated)
    dual_rate: bool = False  # FAST/SLOW WEIGHTS in every gated param (from domain 2)
    og_dream_n: int = 16  # statistics go stale at the upper blocks); covariance = mix*dream + (1-mix)*stored
    lr_sched: Any = None  # LEARN EACH DOMAIN BETTER: 'cosine' = per-domain warm-up (lr_warmup steps) then cosine decay
    lr_warmup: int = 50  # to lr_min_frac x lr by the domain's end (re-warmed at every new domain)
    lr_min_frac: float = 0.1  # to lr_min_frac x lr by the domain's end (re-warmed at every new domain)
    block_auto: bool = False  # use the attribution to set each block's write strength automatically: blocks whose damage
    block_write: Any = None  # e.g. (1,1,0.5,0.5): write strength per block once there is something to protect
    cross_lr: float = 0.01
    cross_min: float = -1.0
    cross_max: float = 2.0
    pg_mode: Any = None  # POLARISATION gating of weight writes: None | 'weight' | 'proj' | 'proj_uniform' | 'proj_seqnov'
    data_free: bool = False  # NO stored samples: sensitivity from each domain's last live batches, orthogonal
    cov_every: int = 10  # data-free covariance sampling: every N steps, token subsample size
    cov_tokens: int = 512  # data-free covariance sampling: every N steps, token subsample size
    lean_stats: bool = False  # SPEED: skip the per-forward unit / MLP / channel drive statistics (only the write gates, growth and importance
    muon_gram: bool = False  # SPEED: Gram Newton-Schulz for Muon (iterate on the n x n Gram matrix, one restart, fp16 GEMMs) for weights with aspect >
    kf_dream: float = 0.0  # LIVE OLD-DOMAIN KEYS (0..1): Kalman input factors mixed with the dream rows' CURRENT input factor (the old domains'
    kf_dream_every: int = 200  # kf_dream_stride-th dream step (merged forward, input side only)
    kf_dream_stride: int = 3
    kf_share_a: bool = False  # True: Linears reading the SAME input (Wk, Wv, Wb, Wa, gate) share one input-covariance computation in the hooks and
    muon_mom_dream: float = 0.0  # >0: SPLIT MOMENTUM - the dream part of the trunk gradient (row-split weight gradient) gets its own Muon momentum
    kf_rank: int = 0  # >0: LOW-RANK + ISOTROPIC whitening factors: top kf_rank eigen-directions kept, the rest of the spectrum replaced by its
    ema_every: int = 1  # SPEED: tail average + averaging pull applied every k steps with k-fold rates (same horizon; 1 = every step)
    cons3: bool = False  # THREE TIMESCALES (Benna-Fusi-style chain): shunt (fast) -> MID store -> main (slow). At each domain end
    cons3_age: int = 2  # Old domains visited >= cons3_age domains ago (graduated) are held to - and dream from - the SLOW
    n_passes: int = 1  # REPEATED PASSES over the whole domain sequence (revisits train the domain's own head; protection
    extra_domains: Tuple[Any, ...] = ()  # further Pile subsets appended after the base five (pile_set_name values)
    lean: bool = False  # LEAN RUN: minimal evaluation - every domain is scored only at the end of each pass (current domain after each
    no_revisit: bool = False  # TRAINING TEXT NEVER REVISITED: each visit reads its shard as non-overlapping windows in random order, each window
    pass_shard_bytes: int = 4000000  # with pass_fresh_data: training text per domain per pass (one shard per pass)
    pass_fresh_data: bool = False  # with n_passes > 1: every pass trains on UNSEEN text - each domain's training text is collected n_passes times
    stat_every: int = 25  # SPEED: host-side diagnostics (worst dream etc.) only every this many steps
    amp: Any = None  # SPEED: 'bf16' = blocks run under bfloat16 autocast (delta-rule solve, norms, heads stay fp32)
    timing: bool = True  # SPEED: per-phase wall-clock per step, measured on regular steps (step % timing_every == 3)
    timing_every: int = 10  # SPEED: per-phase wall-clock per step, measured on regular steps (step % timing_every == 3)
    fast_teacher: bool = False  # FROZEN TEACHERS: the main weights (live minus shunt) and, with three timescales, the slow weights (minus
    fast_kl: bool = False  # FUSED OLD-HEAD KL: all old heads stacked into one matrix -> one matmul / softmax for every old domain
    fast_dreams: bool = False  # RECURRENT DREAM SAMPLER: dreams generated token by token with the recurrent form of the mixer (O(T)
    em_w: float = 0.0  # RESPONSIBILITY-WEIGHTED LEARNING (EM): old heads (readouts only, features detached) learn from the CURRENT
    fast_dream_chunk: int = 256  # max sequences per sampler call (memory: recurrent state per block = rows x d_state^2 / heads)
    emb_shunt: bool = False  # 1. EMBEDDINGS IN THE SHUNT: byte/position embedding changes are tracked in the shunt like the blocks', so the
    surprise_mod: bool = False  # 2. SURPRISE-MODULATED WRITES (predictive coding / neuromodulated plasticity): each block's update is scaled by
    cons_chain_keep: float = 0.75  # domain end L1 <- (1-r1) L1 + shunt, L2 <- (1-r2) L2 + r1 L1, ..., the slow weights get r_K L_K. Each old domain
    gate_dream_relax: float = 0.0  # RESIDUAL GATES: each unit's write gate is opened by relax x c_u, c_u = min(1, the unit's mean |activity| on
    joint_train: bool = False  # REFERENCE: JOINT TRAINING - every batch mixes rows from ALL domains (each row through its own head, so every
    lwf_posterior: bool = False  # POSTERIOR-WEIGHTED CURRENT-BATCH KL (the exact minimiser of the KL-proximal objective is the density-weighted
    lwf_post_floor: float = 0.1  # mixture f* ~ rho_new q_new + lambda rho_old f_old): each old head's per-token KL is weighted by
    feat_anchor: float = 0.0  # FEATURE ANCHORING: weight of a relative-MSE term matching block feat_anchor_block's output on DREAMS to the
    feat_anchor_block: int = 2  # frozen teacher's (function-space protection inside the layers that forget; dreams only, so the new domain is free)
    share_mode: Any = None  # ADAPTIVE DREAM SHARES (dream bank): 'drift' = old domain d's share of the dream rows ~ EMA of its dream KL (how far it i
    share_floor: float = 0.3  # share_mode 'sim': SIMILARITY-WEIGHTED REPLAY (McClelland et al. 2020) - old domains' dream rows ~ their relevance to the
    share_reweight: bool = False  # True: rows reweighted by (1/n_old)/p_d - same objective as equal shares, only the sampling changes
    anchor_mode: Any = None  # LONG-MEMORY ANCHOR on the dream rows (added to the usual KL to the visit-start teacher):
    anchor_replace: bool = False  # True: the anchor's log-probabilities REPLACE the visit-start teacher's targets (one KL, not two)
    state_prior: bool = False  # PER-DOMAIN INITIAL DELTA-RULE STATE: every block's memory starts each sequence from a learned
    lsmem: bool = False  # EXACT LEAST-SQUARES MEMORY: a linear map M[d] from FIXED random n-gram keys (orders 1..lsm_orders, hashed,
    proj_lambda: float = 0.0  # >0: CLOSED-FORM PROTECTION (OWM / gradient projection): each trunk Linear keeps an EMA covariance C of its
    proj_eps: float = 0.05  # covariance EMA rate per collected dream batch
    proj_nodream: bool = False  # True: no dream KL at all (dreams only feed the covariance)
    ngp: Tuple[Any, ...] = ()  # PRIVATE PER-DOMAIN N-GRAM ROWS, e.g. (2,3,4): each domain has its own small hashed n-gram tables whose vector is
    pass_shuffle: bool = False  # passes after the first visit the domains in a fresh random order (seeded): routing cannot rely on the order
    real_w_pass: Tuple[Any, ...] = ()  # REAL-TEXT LOSS WEIGHT PER PASS, e.g. (1.0, 0.0): in pass 2 the weights get NO gradient from the real text's labels (the
    vp_nreal: bool = True  # False: no closed-form head refit on the real labels in passes with real_w_pass 0 (closes the label leak)
    kf_warm_batches: int = 8  # v9.8: dream batches read at visit start for the live input factors (kf_drop_a)
    kf_drop_a: bool = True  # v9.8 (g3): with kf_dream >= 1 the old domains' stored INPUT factors are neither collected nor stored; the visit
    dstep: bool = False  # v9.8 cg8 DIRECT LEARNED STEP (pass-1 visits with old domains, real text on): every dstep_every steps the gradient of a
    dstep_every: int = 10
    dstep_k: float = 0.5
    dstep_rows: int = 4  # held-out text rows per check (drawn once per visit from the stream, never trained on)
    dstep_drows: int = 4  # held-out bank rows per check (bank rows < dstep_hold are never drawn for training)
    dstep_hold: int = 32
    dstep_pass1: bool = True  # only visits with the real-text loss on (strict closed loop in pass 2: no real text, multiplier 1)
    cdet_log: bool = False  # v9.8 cg8 CHANGE-DETECTION LOG (no effect on training): every step the batch-mean top-block representation is compared wi
    samp_graph: bool = False  # v9.8 cg8 CUDA GRAPH for the recurrent bank sampler: after samp_graph_warm eager bytes every byte step (embedding, blocks
    samp_graph_warm: int = 64  # the windowed state written in place at a device-side slot index, heads) is one graph replay; sampling stays eager (same
    self_prot_w: float = 0.0  # cg15b: SELF-PROTECTION ON REVISITS - the revisited slot's own dream bank joins the protected set, its share x this
    self_dream_nreal: bool = False  # in a pass with real_w_pass 0 the visited domain is protected by its own stored dreams as well
    guard: bool = False  # EARLY DRIFT GUARD (needs bank_hold >= guard_rows): in the first guard_span of a visit, every guard_every (fractions of
    stream: bool = False  # NO VISIT BOUNDARIES (implies infer_ctx): one byte stream; the model is never told where a domain ends. It watches its
    ema_tail: float = 0.0  # >0: TAIL AVERAGING - an exponential moving average of all weights (private rows included) with horizon
    ema_adapt: int = 0  # 19 Dec kra151 ADAPTIVE TAIL (needs ema_tail > 0): the averaging horizon follows the time since the last
    ema_adapt_min: float = 8.0
    ema_adapt_span: float = 0.5
    ema_adapt_dlo: float = 0.5  # ema_adapt 3 (needs inf_hjepa and hj_detect): horizon from the cap (surprise >= dhi) down to
    ema_adapt_dhi: float = 3.0  # ema_adapt_min (surprise <= dlo); inf_hjepa 3 = the key observed only (FiLM keeps the label)
    ema_adapt_size: int = 0  # 19 Dec kra152 SWITCH-SIZED PROTECTION (ema_adapt 1/2; needs inf_hjepa and hj_detect): the span of the
    ema_adapt_sn: int = 8
    ema_adapt_sref: float = 0.0
    ema_adapt_slo: float = 0.5
    ema_adapt_shi: float = 2.0
    ema_scope: str = 'all'  # which weights the tail average (and its pull) covers: 'all' | 'mix' (the blocks' sequence-mixing / reading weights only)
    ngo_lr_mult: float = 1.0  # x ngram_lr_mult
    varpro_k: int = 0  # >0: VARIABLE PROJECTION (head first): before the loss, the current head is refit on this batch's (detached) features;
    varpro_mode: str = 'adam'  # the trunk gradient is then taken at the refit head (envelope theorem). 'adam': varpro_k head-only Adam steps (lr x varpr
    varpro_lr: float = 1.0  # 'gn': varpro_k Gauss-Newton steps dW = varpro_lr (C + lam I)^-1 H'(Y - P)/n, C = running mean of H'H/n (online natural
    varpro_lam: float = 0.01  # gradient for the head, prior from all earlier batches), lam relative to mean diag C
    varpro_beta: float = 0.95  # running-covariance EMA factor of the 'gn' refit (per domain, kept across visits)
    whiten_bf16: bool = False  # True (GPU): the Fisher whitening products around Muon's Newton-Schulz in bf16 (tensor cores) - ~0.6% change of the step
    muon_batch: bool = False  # True: Muon's Newton-Schulz for all same-shape trunk matrices in ONE batched call per shape (same arithmetic, ~29 small
    varpro_batch: bool = False  # True: the refits solve (C + lam I) X = H'(P - Y) / n directly (LU), all old heads of a step in ONE batched call
    varpro_inv_every: int = 1  # the refits' inverse (C + lam I)^-1 recomputed every this many uses per head (cached in between: GPU time)
    varpro_old: bool = False  # VARPRO FOR EVERY HEAD: each OLD head also gets one 'gn' refit per step on its own dream rows towards their stored
    muon: bool = False  # MUON for the trunk: every 2-D weight in the blocks gets orthogonalised Nesterov momentum (5 Newton-Schulz steps),
    muon_lr: float = 1.0  # update RMS matched to Adam (0.2 sqrt(max(m,n)); Moonshot 2025) at lr x muon_lr; Adam for everything else.
    muon_ns_steps: int = 5  # cg12a: Newton-Schulz iterations per Muon step (5 = standard; 3 = cheaper, weak directions amplified ~41x instead of ~490
    muon_mom: float = 0.95  # Zero rows / columns of a gradient stay zero (private / reserve units keep their isolation).
    dec_prot: float = 0.0  # >0: DECOUPLED PROTECTION (AdamW-style): the dream-KL gradient of the trunk's 2-D weights is taken OUT of the Muon
    dec_mode: str = 'move'  # normalisation and applied as a plain step lr x muon_lr x dec_prot x 0.2 g / rms_long(g) (per-matrix scalar RMS over ~100
    pmuon: bool = False  # PROTECTED MUON (use with muon): real-text KRONECKER FISHER memory. Every kf_every steps one extra forward/backward on th
    kf_every: int = 10
    kf_lam: float = 1.0
    kf_kalman: float = 0.0  # >0: KALMAN-CONSISTENT strength: the whitening's lam becomes kf_lam x kf_kalman / (visits the OTHER domains have contribu
    kf_kalman_max: int = 0  # >0: the visit count is capped here (discounted Kalman: precision saturates instead of freezing the trunk on long runs)
    probe_visits: Tuple[Any, ...] = ()  # DREAM-SOURCE PROBE (diagnostic, training unchanged): at these visits, before and after training, each old domain's real-
    dctl: str = ''  # DRIFT-BUDGET DREAM CONTROLLER (bank-free closed loop; replaces sleep pressure): dream RATE r (weight fixed at 1, the
    dctl_rel: float = 1.5
    dctl_rmin: float = 0.125  # lowest dream rate (1 in 8 steps)
    dctl_calwin: float = 0.0  # >0: PER-VISIT CALIBRATION - dream every step for the first dctl_calwin of each visit; each domain's allowance is then
    kf_sketch_tok: int = 4096  # rows of each collected batch used for the sketch (strided subsample; 200 collections per visit)
    ema_pull_rel: float = 0.0  # >0: the pull scaled to the averaging window instead: per step 1 / (ema_pull_rel x horizon), horizon = ema_tail x visit
    kf_maxdim: int = 4096  # factors larger than this are kept diagonal (memory)
    kf_source: str = 'sample'  # 'sample': extra forward/backward with model-sampled labels (true Fisher); 'main': the factors come FREE from the
    kf_chunk: int = 0  # kra190 MEMORY: > 0 - the Fisher hook squares its fp32 input copy this many rows at a time (same statistics, other summat
    pmuon_outside: int = 0  # 16 Dec gradient-maths review: protected Muon whitens ONCE, after Newton-Schulz (P_G polar(u) P_A) instead of before and 
    bl_plain: int = 0  # 14 Nov BASELINES (platypus.baselines; README open question 1): 1 = the system's own protections OFF (dreams, Fisher-whit
    bl_ewc: float = 0.0  # > 0: online EWC with this weight (diagonal empirical Fisher of bl_ewc_batches batches at each visit's end)
    bl_ewc_batches: int = 8
    bl_er: float = 0.0  # > 0: stored-example replay - every step adds bl_er x the loss on a stored batch of another slot (needs replay_buffer_bat
    bl_adapter: int = 0  # > 0: per-episode adapters of this rank, the trunk frozen after the first visit
    bl_ad_lr: float = 0.003
    mem_gc: int = 0  # 30 Dec kra202: a full garbage collection and cache release at the start of each visit (before its teachers are built)
    trace_lesion: Tuple[Any, ...] = ()  # cg19 (2) TRACE LESION: true domains whose visits are SKIPPED from pass trace_lesion_pass (0-based) on: no traces,
    trace_lesion_pass: int = 2  # no replay (their old dreams stay) - does the knowledge hold without the hippocampus?
    lm_rank: int = -1  # >=0: LOW-RANK DREAM MERGE (REM-like weight-space consolidation) after every no-real-text visit: for each old domain
    lm_steps: int = 20
    lm_lr: float = 0.001
    lm_rows: int = 16  # dream rows per fitting step
    lm_val: int = 32  # held-out bank rows per domain for the check (never fitted)
    lm_merge: str = 'ties'  # 'ties' (trim 80% smallest, elect sign, mean of agreeing) | 'mean' | 'sum'
    lm_scales: Tuple[Any, ...] = (1.0, 0.5, 0.25)
    lm_eps: float = 0.0  # no old domain's held-out dream KL may rise above (1 + lm_eps) x its value before
    lm_cur_eps: float = 0.01  # and the visited domain's last verified replays may not move by more than this KL (nats/byte)
    sem_share: float = 0.0  # >0: SEMANTIC ROWS (shared memory): every episode admitted to the long-term store also leaves a TRACE-FREE copy in its
    nrem_res: int = 0  # >0: NREM v1 - a RESERVOIR of the visit's verified windows (bytes + the frozen teacher's evidence-blended targets, top-k,
    nrem_tgt: str = 'teacher'  # 'teacher': KL to the stored teacher targets | 'bytes': cross-entropy on the stored verified bytes only (no teacher infor
    nrem_mix: float = 0.0  # CROSS-DOMAIN NREM: this share of every NREM batch is drawn from OTHER domains' kept samples (each domain keeps the sampl
    nrem_mix_sel: str = 'signal'  # 'signal': other-domain windows with the highest remaining signal | 'rand': uniform
    nrem_own_sel: str = 'signal'  # current-visit windows: 'signal' (highest remaining) | 'rand' (uniform; use with nrem_retire<0)
    nrem_k: int = 8  # windows per NREM step, highest remaining reducible signal first
    nrem_retire: float = 0.25  # retire a window when its remaining signal falls to this share of its value at storage
    prot_decay: float = 1.0  # <1: PROTECTION DECAYS WITH DISUSE: an old domain's dream rows are weighted prot_decay ** (visits since its last visit)
    trunk_lr_mult: float = 1.0  # Adam CONTROL for muon: the Adam update of the same 2-D block weights scaled by trunk_lr_mult (everything else unchanged)
    sim_rows: int = 64
    dp_steps: int = 1  # 2: DELTAPRODUCT (Siems et al. 2025) - two delta-rule writes per token (keys/values/strengths from extra projections
    ngpi: Tuple[Any, ...] = ()  # PRIVATE INPUT ROWS: per-domain hashed n-gram tables (these orders) added to the trunk's INPUT (next to the shared
    adam_fused: bool = False  # SPEED: fused CUDA Adam (one kernel for all parameters; GPU only)
    strand_kind: Any = None  # CROSS-DOMAIN STRANDS (streams): 'switch' = teacher A writes, teacher B continues from a random point;
    strand_share: float = 0.25  # share of each dream batch (the single-domain streams supply the rest)
    strand_route: Any = None  # gradient multipliers for strand rows (default: dream_route), e.g. (0,0,0,1,1) = blocks 2-3 only
    strand_gap: int = 32  # switch strands: no KL for this many positions after the switch (teacher B settling on A's context)
    strand_floor: float = 0.1  # pairs drawn by data-free HEAD CONFUSION (pairs the old heads confuse = where domains share the network),
    strand_pair_mode: str = 'confusion'  # 'confusion' (pairs the heads confuse), 'anti' (pairs they separate best) or 'uniform'
    strand_blend_w: float = 0.5  # blend strands: mixture weight of teacher A
    strand_anchor: float = 0.0  # weight per block of OLD-SUBSPACE feature anchoring on strand rows: relative error of the block output's
    strand_anchor_blocks: Tuple[Any, ...] = (2, 3)  # component inside the top directions (strand_anchor_energy of the energy) of the visit-start network's
    share_blocks: Any = None  # DREAM ONLY THE SIMILARITIES in these blocks, e.g. (2,3): the dream gradient reaching each block's own
    share_spec: float = 0.0  # multiplier for the remaining (domain-specific) component (0 = similarities only)
    share_keep: float = 1.0  # multiplier for the shared component (0 with share_spec=1 = 'differences only')
    share_thr: float = 0.6  # shared = eigenvalue of the mean of the domains' projectors >= this (~ used by more than half the domains)
    samp_lowp_mm: bool = False  # SPEED (bank write): windowed sampler's window products in bf16 straight from the bf16 window (was: the whole
    samp_window: int = 0  # SPEED A2 - WINDOWED SAMPLER: >0 = the recurrent sampler keeps the last samp_window rank-1 writes per head
    samp_bf16: bool = False  # (u_j, k_j and the decay up to now) instead of the full state matrix; bf16 storage of u, k
    samp_rescore: bool = True  # with the windowed sampler, the dreams' KL TARGETS are recomputed by the EXACT teacher in one parallel pass
    gate_every: int = 1  # SPEED A4 - write gates recomputed every gate_every steps (cached in between; they barely move in a visit)
    merge_dream_fwd: bool = False  # SPEED A6 - real batch and dream batch in ONE forward pass (statistics from the real rows only; identical)
    cov_skip: bool = False  # SPEED - no running input covariances when nothing uses them (orthogonal gate off)
    lwf_metric: bool = False  # B1 - FISHER-METRIC current-batch KL: sum over old heads of KL(teacher||live) ~ 0.5 df^T G df with G = sum_d
    lwf_every: int = 1  # B2 - current-batch KL (and its teacher pass) only every lwf_every steps, weight x lwf_every
    write_gate_open: bool = False  # ABLATION: every write gate (unit, channel, embedding thresholds) forced open - updates pass in full, but the
    uniq_rate: float = 0.002  # adaptation rate of each block's 'seen so far' input statistics (~350-step half-life)
    uniq_base_rate: float = 0.005  # adaptation rate of the block's typical novelty level
    uniq_thr: float = 1.25  # activate when novelty / typical novelty exceeds this
    uniq_shrink: float = 0.1  # covariance shrinkage for the whitened distance
    uniq_min_stats: int = 50  # steps of statistics before the detector starts
    uniq_warmup: int = 200  # no activation before this many steps of detector history
    recruit_every: int = 25  # steps between activation decisions
    recruit_rate: float = 0.5  # units per event = recruit_rate * base count * min(ratio - 1, 2)
    orth_energies: Tuple[Any, ...] = (0.5, 0.8, 0.9, 0.99)  # old-subspace energy thresholds (trade-off curve) for the layer-level counterfactual
    orth_unit_energy: float = 0.9  # per-unit subspace energy (protected MLP units)
    use_write_threshold: bool = True
    theta_low: float = 0.5  # random base threshold range (drive is normalized to mean 1)
    theta_high: float = 1.5  # random base threshold range (drive is normalized to mean 1)
    theta_temp: float = 0.2  # softness of the threshold gate
    imp_alpha: float = 1.0  # threshold rise per unit of accumulated importance
    theta_floor: float = 0.05  # min write so sub-threshold units can still wake up
    batch_size: int = 16
    lr: float = 0.002
    steps_per_task: int = 800
    meta_lambda: float = 0.5  # weight on plasticity vs forgetting in the FD meta-objective
    meta_every: int = 10  # measure the gate's forgetting effect every N steps
    meta_lr: float = 0.001  # MAML meta-controller optimizer LR


@dataclass
class ReplayConfig:
    """Dreams, closed-loop conduit replay, routing, and sleep scheduling."""
    replay_buffer_batches: int = 0  # >0: dedicated replay store of this many batches per domain (else the small prior_buffer)
    hs_alpha: float = 0.1  # byte-pair count smoothing
    hs_temp: float = 1.0  # posterior sharpness (scales the cumulative log-likelihood)
    shunt: bool = False  # SHUNT & CONSOLIDATE: interfering (old-subspace) part of writes kept in a shunt store,
    shunt_every: int = 200  # steps between consolidations (make it divide steps_per_task: last one at domain end)
    shunt_batches: int = 4  # recent current-domain batches used for distillation
    shunt_T: float = 1.0
    shunt_old_weight: float = 1.0
    shunt_mode: str = 'subspace'  # 'subspace' = only the interfering part goes to the shunt; 'all' = all new learning (fast store)
    shunt_consol: str = 'periodic'  # 'periodic' = separate distillation bursts; 'continuous' = old memories (main weights)
    shunt_kl_mode: str = 'fixed'  # 'fixed' | 'learned' (per-old-domain weight learned, uncertainty weighting) | 'confidence'
    dream: bool = False  # DREAM PROBES (no stored data): each old head samples text from the MAIN weights (which
    dream_n: int = 64
    dream_len: int = 128
    dream_batch: int = 8
    dream_weight: float = 1.0
    dream_temp: float = 1.0
    dream_adapt: bool = False  # ADAPTIVE dream weight per old domain: multiplied by exp(lr*(dreamKL/target-1)) each
    dream_rollback: bool = False  # DAMAGE ALARM + ROLLBACK: the shunt is snapshotted every rb_every steps; if an old domain's
    topic_mode: bool = False  # DYNAMIC TOPICS (no domain labels in training): the byte-context topic tracker spawns topics
    recon_blocks: Tuple[Any, ...] = (2, 3)  # of recon_blocks, each layer's output on an old domain's dreams is pulled back towards what
    recon_lr: float = 0.1  # the main weights produce: W += lr*(v_old - W k)k^T / (N*mean|k|^2), k = live layer input
    recon_layers: Tuple[Any, ...] = ('Wk', 'Wv', 'gate', 'Wout', 'mlp_in', 'mlp_out')  # v2: correct only these layers (output projections: Wout, mlp_out)
    recon_new_energy: float = 0.5
    recon_cap: float = 1.0  # (4) robust weight 1/(1+KL_t/cap) per dream token (as the dream KL): degenerate dreams count less
    recon_sleep: int = 0  # (3) >0: no corrections during training; this many SLEEP steps at the end of each domain,
    dream_decay: float = 0.0  # >0: dream weight falls linearly over each domain to (1 - dream_decay) x dream_weight
    dream_recency: Any = None  # SYSTEMS CONSOLIDATION - dreams guard RECENT memories: old domain d's share of the dream budget
    dream_graduate: Any = None  # domains of age >= this GRADUATE: dream share dream_grad_floor (0 = no dreams, structural
    dream_grad_floor: float = 0.0  # protection only; >0 = occasional maintenance dreams)
    dream_cap: float = 0.0  # >0: ROBUST dream KL, per-token KL -> cap*log(1+KL/cap) (bounded influence of outliers)
    dream_refresh: int = 50  # every N steps, dream_batch fresh sequences replace the oldest in one old domain's pool
    sleep_kmax_pass: Tuple[Any, ...] = ()  # per-pass dream floor, e.g. (3,4,5,6,6): while every old domain is under budget, dream every k-th step in pass p
    dream_mom: float = 0.0  # DREAM MOMENTUM beta (>0): running average of the trunk's dream-loss gradient (split from the real rows' at no
    sleep_fixed: float = 0.0  # >0: OPEN LOOP - constant sleep pressure (the GPU loop sat at sleep_pmin 0.5 all run) and the per-pass dream floor
    bank_hold: int = 0  # >0: the first bank_hold rows of every bank are never trained on; at each visit end [bank holdout] prints the
    dream_lazy_rows: bool = False  # SPEED: the dream decision (closed loop / drift budget) is taken BEFORE the merged forward, so on skipped steps
    nov_pool: int = 0  # NOVELTY RESERVE: number of closed MLP slices per block (0 = off). A slice opens only on a visit whose text is
    nov_frac: float = 0.25  # slice width as a share of the active MLP width (2 d_model init_mlp_mult)
    nov_token: bool = False  # PER-TOKEN gate: each slice fires only on positions whose n-gram (table nov_table, either hash) was rare
    borrow_w: float = 0.0  # FORWARD BORROWING: the CURRENT head also learns from old domains' dreams (soft targets = the old teacher), each
    borrow_mode: str = 'posterior'  # 'posterior' = relevance from the label-free posterior; 'grad' = BORROW ONLY IF IT HELPS: every borrow_check steps,
    borrow_check: int = 25
    borrow_first: bool = False  # borrow only on a domain's FIRST visit (when it has the least data of its own)
    dream_stack: bool = False  # FASTER STREAM GENERATION: every row of a refill (warm and cold streams, every teacher) in ONE recurrent loop -
    dream_cache: bool = False  # CACHED DREAM TARGETS: the teacher log-probabilities computed while sampling are stored with each dream
    dream_onpolicy: float = 0.0  # ON-POLICY DREAMS (GKD / self-distillation): this share of every dream batch is sampled from the LIVE network (old
    dream_burnin: int = 0  # DREAM BURN-IN: the KL on dreams ignores the first dream_burnin positions (they start from a newline with no
    dream_pool_mult: float = 1.0  # LARGER DREAM POOLS: every old domain's pool (and initial generation) x this, same per-step dream batch -> each
    dream_stream: bool = False  # CONTINUOUS DREAM STREAMS: instead of pools, parallel per-domain streams from the frozen teacher; every chunk = a
    dream_stream_prompt: int = 64  # dream_stream_prompt-byte prompt (the tail of the stream's previous chunk: mid-text, like a real window start; no KL)
    dream_stream_block: int = 100  # + fresh bytes up to dream_len; chunks for the next dream_stream_block steps generated in one batched call; each
    dream_every: int = 1  # >1: the dream KL (and dream borrowing) only every dream_every steps, weight x dream_every (Adam's momentum
    dream_temp_low: float = 1.0  # v9.8 cg10: dream temperature for LOW-ENTROPY domains (BPC on the first visit's last real batches below dream_temp_bpc),
    dream_temp_bpc: float = 0.0  # decided once at the first visit (no real text read later); 0 = off
    dream_reuse: bool = False  # with dream_every=k: the dream term at NORMAL weight on its steps (own forward/backward), its gradient cached and
    bank_rec: bool = False  # dream bank written with the RECURRENT sampler (O(T): needed at 1024-byte windows) from the visit-end weights
    bank_chunk: int = 512  # rows per recurrent-sampler call when writing the bank (memory: rows x the recurrent state)
    dream_head_grad: Any = None  # None: old heads frozen in the dream KL (only the trunk is pulled back); 'both': old domains' heads ALSO
    infer_ctx: bool = False  # LABEL-FREE CONTEXT: at each visit the domain is NOT given - the first infer_batches batches are scored by every existing
    infer_batches: int = 4  # slot (head + private rows); a revisit of the best slot if its BPC is within infer_delta of that slot's reference
    infer_gap_eps: float = 0.0  # cg13: >0 = GAP RULE when every slot is used (see infer_slot_rep); 0.1 replays 10/10 on cg9 and cg10
    infer_proto_guard: float = 0.15  # cg13: with the gap rule, a clear prototype overrides only within this many bits of the lowest BPC (cg13 CPU
    infer_tiebreak: bool = True  # cg13: False = no prototype tie-break between two slots within 0.1 bits (cg10: a near-tied prototype sent PubMed
    infer_delta: float = 0.3  # (its BPC at the end of its last visit), else a NEW slot. Heads, private rows, banks, dreams all follow the slot
    infer_rep: bool = False  # v9.8 cg9 REPRESENTATION ROUTING (with infer_ctx): every slot keeps a PROTOTYPE, the mean top-block output on its visit's
    infer_margin: float = 0.6
    infer_drift_fix: int = 0  # cg20x ROUTING FIX: slot gaps corrected for trunk drift, measured on each slot's own dream-bank rows (see route_fix)
    infer_proto_gap: float = 0.0  # cg14d: >0 = with the gap rule, a clear prototype overrides only if ITS slot's BPC is within this many bits of that slot'
    infer_delta_new: float = 0.0  # cg13c: revisit threshold used ONLY while slots are still free (0 = use infer_delta). cg13b visit 3: PubMed +0.290
    infer_contrast: float = 0.0  # 19 Dec kra156 CONTRAST RULE (slots free): revisit the lowest-BPC slot if it beats the next best by >= this many bits, el
    ctx_carry: bool = False  # CONTINUOUS CONTEXT: every batch row is a lane that reads its part of the shard in order, and each block's delta-rule
    ctx_lanes: bool = False  # control: the same lanes (consecutive segments) without carrying the memory
    ctx_bptt: int = 1  # WRITE-PATH TRAINING ON REAL TEXT (with ctx_carry): every training row is K = ctx_bptt CONSECUTIVE segments of its lane
    recon_w: float = 0.0  # REPLAY TRAINING (memory as a CONDUIT): with real-text gradient on, recon_rows windows per step are encoded into their
    recon_rows: int = 8  # end-of-window delta-rule memory (differentiable) and the model is trained to REGENERATE each window starting from its
    recon_mark: bool = False  # REPLAY TRAINING v2 (harness encoder/decoder): each of recon_rows random cd_seg-byte SEGMENTS is encoded into its
    cd_w: float = 0.0  # CONDUIT REPLAY (Stage C, the harness recipe): in passes whose real_w_pass is 0, cd_rows random cd_seg-byte segments of t
    cd_rows: int = 16  # current real batch are encoded into delta-rule traces by a FROZEN teacher (the visit-start weights), replayed free-runni
    cd_seg: int = 64  # from the trace (cd_mark, temperature cd_temp), checked for EXACTNESS by re-encoding the replay (trace mismatch <= eps; u
    cd_tries: int = 4  # cd_tries draws for the inexact rows), and the student learns the teacher's trace-conditioned targets reading the replay 
    cd_temp: float = 0.7  # ORDINARY text (KL, weight cd_w; inexact rows count 1/4). The weights never get a gradient from the real bytes.
    cd_mark: int = 1  # segments (the numerical floor of the kernels)
    cd_chain: int = 1  # conduit: windows of cd_chain x cd_seg bytes, each sub-segment with its own trace, joined for the student
    cd_ngp_frozen: bool = False  # conduit student pass reads the private n-gram rows without training them (10x lr: they blew up)
    cd_fac: bool = False  # FACTORED TRACES: a segment's memory kept as its per-token write terms (U, K) with S = U^T K, exact (the
    cd_lr: float = 1.0  # conduit update scale: conduit-only steps move the weights by cd_lr x a normal step (Muon + clipping make the
    cd_gen_chunk: int = 1024  # conduit replay generated in chunks of this many segments (x tries) - bounds memory at full-window volume
    cd_inc: bool = False  # INCREMENTAL REPLAY GENERATION: each new byte runs the local-filter block over the prefix (or the last
    cd_inc_win: int = 0  # > 0: window of the local-filter block (must cover its width + the n-gram orders); 0: the whole prefix
    cd_greedy: bool = False  # first try GREEDY for every segment; the remaining cd_tries - 1 tries SAMPLED, only for segments still inexact
    cd_eps_every: int = 50  # the self-mismatch tolerance re-measured every cd_eps_every conduit steps (cached in between)
    cd_skip_real: bool = False  # conduit steps (real_w 0): the zero-weighted real-text loss gets no trunk backward (features without grad)
    cd_recon_w: float = 0.0  # > 0: REPLAY TRAINING ON EXACT REPLAYS in conduit passes: cd_recon_rows exact replayed segments are encoded by the
    cd_recon_rows: int = 16  # LIVE model (gradient into the encoder) and decoded [mark] + segment[:-1] -> segment from that memory, as in pass 1;
    cd_fok: bool = False  # v7 CONFIDENCE GATE (parallel sampled tries): each try's confidence = sum log p(chosen byte) during generation; a
    cd_fok_far: float = 0.005  # piece whose most confident try clears its domain's threshold is accepted WITHOUT the re-encode check; uncertain
    cd_fok_chk: float = 0.05  # pieces + a random cd_fok_chk share of confident ones are checked; threshold = lowest confidence with <= cd_fok_far
    cd_fok_min: int = 20000  # inexact tries above it among the checked tries (after cd_fok_min checked tries for that domain)
    cd_fok_1try: float = 0.0  # > 0: ONE try per piece once the domain's running exact share reaches this (two below it)
    cd_runs: bool = False  # v7 EXACT RUNS: where an exact run follows an inexact piece, the student's memory is RESET cd_run_skip bytes into
    cd_run_skip: int = 7  # the run (log decay -30), once the local-filter block's 7-byte reach (filter width 4 + n-grams up to 4) lies inside
    cd_runs_any: bool = False  # v9h (with cd_runs): reset after EVERY inexact piece (partial-credit prefixes get clean context too)
    cd_runs_mask: bool = False  # v9 FIX 1 (with cd_runs): each exact run after an inexact piece is read as its OWN CLEAN SEGMENT - the local filter
    cd_run_excl: int = 0  # and the n-gram contexts do not reach across the run start, the memory is reset AT it; the run's first byte (+
    cd_lr_teach: bool = False  # v9 FIX 2b: the conduit step scaled by the share of positions that teach (parameter interpolation, as cd_lr)
    cd_reuse: int = 1  # v9 ROUTE 3: replays generated every cd_reuse-th conduit step; the steps between learn again from the last batch
    cd_repair: bool = False  # v9e: GREEDY first try + key-row error localisation + cd_repair_n repairs at the first wrong byte
    cd_repair_n: int = 1  # repairs per piece (each excludes the byte found wrong, greedy after it)
    cd_hint_frac: float = 0.0  # cg12b HINTS (local hint test: readable traces 81 -> 281 of 300): when a piece's trace is written, the true
    cd_hint_piece: int = 2  # at most this many hints per piece
    cd_hint_adapt: float = 0.0  # cg13: >0 = hint budget per call = this x the teacher-forced wrong bytes (one host read per call), clamped to
    cd_hint_min: float = 0.02  # [cd_hint_min, cd_hint_max] of the replayed bytes (replaces cd_hint_frac)
    cd_hint_max: float = 0.08
    cd_partial: bool = True  # (with cd_repair) the key-verified prefix of an inexact piece teaches (partial credit)
    cd_keytol: float = 0.02  # key-row tolerance floor (relative row distance); max(this, 10 x the re-encode noise)
    cd_first_block: bool = False  # v9e: checks re-encode only up to the first delta block; exact iff no key row differs (with cd_repair)
    cd_floor_lo: float = 0.0  # v9e LOW-EXACT FLOOR (cd_floor_hi > cd_floor_lo): conduit weight 0 at a running verified-position share
    cd_floor_hi: float = 0.0  # <= lo, full at >= hi, linear between
    cd_floor_every: int = 4  # at weight 0: only every this-many-th conduit call generates (to keep measuring), the others skip
    cd_buf: float = 0.0  # v9f REPLAY BUFFER: share of each pass-2 conduit step's windows taken (at random) from a short-lived buffer
    cd_buf_visits: int = 2  # of OTHER domains' verified replay windows, kept for this many later visits
    cd_buf_detach: bool = False  # v9g: buffered windows read with their domain's head + private units DETACHED (they train the shared trunk only)
    cd_graph: bool = False  # SPEED: conduit replay generation recorded as CUDA GRAPHS (one per byte position and batch size; replayed with one
    cd_graph_pad: bool = True  # pad variable batch sizes (the repair pass) up to a power of two (the extra rows copy row 0 and are discarded),
    cd_graph_min: int = 2  # (unpadded sizes) uses of a batch size before it is recorded
    cd_graph_check: int = 25  # self-check (graph vs eager logits, same inputs) on the first call of every new graph set and then every N calls
    cd_graph_tol: float = 0.1  # self-check tolerance: max |logit difference| / max |logit|; above it (or < 95% same top byte) graphs are switched off
    cd_graph_rows: int = 512  # graphs are recorded for at most this many rows; larger batches run as several replays of the same graphs
    cd_graph_max_rec: int = 800  # safety: more recordings than this in a run means graphs are being rebuilt too often -> eager
    cd_graph_free_gb: float = 6.0  # MEMORY GUARD: a new graph set is recorded only while at least this much GPU memory is free (else that batch size
    cd_slot: bool = False  # v9.8 cg5 SLOT MEMORY for generation: each segment's factored memory sits in a FIXED-SIZE buffer (trace factors + one slo
    cd_slot_check: int = 0  # TEST: the first N generation calls also run the old path on the same inputs and report the largest log-probability diffe
    cd_graph_check2: int = 250  # self-check interval after the first 40 self-checks (cd_graph_check before that)
    cd_sync_find: int = -1  # >= 0: at this conduit call, report every operation that makes the CPU wait for the GPU (code line and count)
    cd_graph_fake: bool = False  # TEST ONLY (CPU): the graph plumbing (static buffers, padding, state passing) with the forward re-run instead of replayed
    cd_nosync: bool = False  # v9d: sync-free conduit bookkeeping (gate calibration, statistics, slicing) - same decisions, fewer CPU-GPU syncs
    cd_mis32: bool = False  # v9c: exactness-check Grams in fp32 (TF32 off) + fp64 combination, not whole traces cast to fp64
    cd_gen_chunk1: int = 0  # v9c: > 0: generation chunk (pieces) for domains on ONE try (cd_fok_1try reached)
    cd_prof: bool = False  # v9: profile of a conduit GENERATION step at the conduit calls in cd_prof_calls (first generation step from there)
    cd_prof_calls: Tuple[Any, ...] = (50, 1650)  # (50: the first pass-2 domain; 1650: the 5th, typically high exactness - single try, confidence gate on)
    rs_sel: bool = False  # v8 SELECTIVE REPLAY TRAINING: of the recon_rows (pass 1) / cd_recon_rows (conduit) replay-training pieces, a rs_frac
    rs_frac: float = 0.5  # share is sampled from a pool rs_pool x larger in proportion to p(1 - p), p = exp(-L x the live model's
    rs_pool: int = 4  # teacher-forced replay loss per byte) (scored without gradient: the BORDERLINE pieces), the rest at random
    cd_par: bool = False  # conduit: all tries of all rows generated as ONE batch (GPU: one model call per byte instead of one per byte per try)
    cd_eps_floor: float = 1e-09  # exactness tolerance floor (GPU batch-size-dependent numerics: 1e-4; a single wrong byte gives ~1e-2)
    cd_inexact_w: float = 0.25  # conduit weight of an INEXACT replay row (exact rows 1; 0 = learn from exact replays only)
    cd_teacher: str = 'frozen'  # 'live': NO TEACHER COPY - the live model encodes, replays, checks and makes the targets in every step | 'domain': PER-DO
    cd_fixed: bool = False  # conduit teacher FIXED for the whole no-real-text phase: the weights at its first conduit step (= end of the last
    ctx_jump: int = 0  # >0: every ctx_jump segments all lanes jump to fresh random places (memory reset): episodes of ctx_jump segments,
    ctx_jump_keep: bool = False  # True: the memory is NOT reset at a jump - each episode starts from the memory of another document of the same
    slot_mem: bool = False  # MEDIUM-TIMESCALE MEMORY PER SLOT: every slot d keeps a persistent delta-rule state S_d per block; its real rows start
    slot_mem_gamma: float = 0.98
    dream_pair_full: bool = False  # WRITE-PATH TRAINING (with dream_pair > 0 for the 2 x length bank): every dream row is a WHOLE 2 x seq_len dream
    dream_pair: float = 0.0  # PAIRED-DREAM EPISODES (learning to use carried memory): the bank holds 2 x seq_len dreams with stored targets from the
    sleep_eps: float = 0.0  # >0: CLOSED-LOOP DREAMING (sleep pressure): each old domain d has a pressure p_d (init 1, kept across visits) multiplying
    sleep_eta: float = 0.02  # its dream-KL weight; after every dream step p_d <- clip(p_d exp(sleep_eta (KL_d / sleep_eps - 1)), sleep_pmin, sleep_pma
    sleep_pmin: float = 0.25  # with KL_d the domain's own dream KL this step (dual ascent on the budget KL_d <= sleep_eps nats/byte): protection binds
    sleep_pmax: float = 8.0  # only where a domain actually drifts; fragile domains get more, stable ones less
    sleep_rel: float = 0.0  # >0: RELATIVE budgets instead: domain d's budget = sleep_rel x its own reference KL (mean of its first 20 dream measureme
    bank_keep: int = 0  # with bank_roll: the first bank_keep rows of every bank are never re-dreamed (a small persistent ANCHOR with the domain's
    sleep_ref_frac: float = 0.0  # >0: the relative budget's reference = the first sleep_ref_frac x steps_per_task dream measurements (default: 20).
    sleep_kmax: int = 1  # >1: ADAPTIVE DREAM RATE - dream only every sleep_kmax steps (weight x k) while every domain's smoothed KL is under its
    bank_roll: float = 0.0  # >0: ROLLING DREAM REFRESH: at every visit end, bank_roll of every OTHER old domain's bank rows (oldest first, cyclic) ar
    cd_reuse_k: int = 0  # >0: SPACED REPLAY REUSE (same domain), see cd_reuse_mode
    cd_reuse_lag: int = 15
    cd_reuse_mode: str = 'uniform'  # 'uniform' | 'mix' (half by fragility, half uniform) | 'upw' (fragile pieces x cd_reuse_upw) | 'loop' (maintenance loop)
    cd_gate_mode: str = 'surprise'  # with cd_gate_keep: 'surprise' (most surprising pieces) | 'kpp' (DIVERSITY: k-means++ / BADGE-style sampling on each
    dream_sim: str = ''  # SIMILARITY-WEIGHTED DREAMS (SWIL, McClelland et al. 2020): within each old domain, the dream row is picked among
    dream_sim_k: int = 4
    cd_store_cap: int = 0  # >0: BOUNDED LONG-TERM STORE (hippocampus): windows admitted by REDUCIBLE SIGNAL (+ random share), kept ACROSS visits,
    cd_store_adm: float = 0.25  # share of each call's rows admitted by the highest positive reducible signal
    cd_store_rand: float = 0.0625  # + each row admitted at random with this probability (~20% of admissions: frequency)
    cd_store_k: int = 8  # stored windows re-checked (and re-taught) per conduit step
    cd_store_retire: float = 0.25  # retire when the window's remaining signal (positive part, per piece) has fallen to this share of its value at admission
    cd_store_admit: str = 'rho'  # 'rho' (reducible signal) | 'rand' (control: the same number admitted at random)
    sleep_nrem: float = 0.5  # share of them NREM (hippocampal: re-replay the long-term store's tagged windows, highest signal first; retire)
    sleep_ctrl: bool = False  # control: the same extra steps, but awake (the visit simply continues)
    sleep_ctrl_bytes: bool = False  # with sleep_ctrl: the extra AWAKE steps teach the fresh checked replays by next-byte cross-entropy only (no teacher
    cd_bytes_all: bool = False  # pass-2 replay steps teach the checked replays by next-byte cross-entropy on the verified bytes INSTEAD of the KL to
    cd_bytes_w: float = 1.0  # with cd_bytes_all: the share of the byte CE; the rest stays the KL to the teacher's targets (0.9 = mostly bytes)
    cd_gate_keep: float = 0.0  # >0: SURPRISE-GATED REPLAY (test): only the most surprising share of each call's replayed pieces teaches (surprise = the 
    cd_sig_every: int = 0  # >0: REPLAY-SIGNAL DIAGNOSTIC every this many conduit calls (no training effect): distribution of the learning signal per
    cd_evid_w: float = 0.0  # EVIDENCE TARGETS (pass-2 closed loop): at positions where the teacher's top byte differs from the VERIFIED replayed byte
    dream_prio: float = 0.0  # cg16: PRIORITISED DREAM ROWS within each old domain's bank: this share of rows is drawn in proportion to the row's KL
    dream_prio_sync: int = 8  # priorities copied to the host every this many dream steps (one sync)
    borrow_aff: float = 0.0  # >0: AFFINITY-WEIGHTED BORROWING - at each visit start the old heads score the first real batch; old domain d's borrowing
    bank_targets: int = 0  # >0: STORED TARGETS - at the bank write, the visit-end weights' top-k log-probabilities per byte are stored
    bank_tgt_cpu: bool = False  # keep the stored targets in CPU memory (rows moved to the device per step)
    bank_tgt_chunk_big: int = 0  # >0: rows per target forward when the CHUNKED delta solve is active (no T x T matrices held), e.g. 128 - fewer, larger pa
    bank_tgt_chunk: int = 32  # rows per forward when the targets are computed (the torch solve holds B x heads x T^2 matrices)
    bank_tgt_tail: str = 'bin'  # 'bin': KL over the top-k bytes + ONE bin for the rest (the student's tail shape is free); 'uniform'
    dream_bank: int = 0  # >0: REPLAYED DREAM BANK instead of the sequential streams: at the end of each domain's visit, this many dream
    dream_parallel: int = 0  # >0: PARALLEL (JACOBI) DREAMS instead of the sequential streams: each step, dream_batch rows of the CURRENT
    dream_early_mult: float = 1.0  # EARLY-VISIT DREAM BOOST: dream weight x this at the visit start, falling linearly to x1 at dream_early_steps
    dream_early_steps: int = 200  # (drift peaks early in each visit: the newest old domain's dream KL 0.061 at step 200 -> 0.009 at step 800)
    dream_content: int = 0  # >0: CONTENT-ONLY DREAMS in the top dream_content blocks: dream rows' inputs to the output ("content") projections
    dream_route: Any = None  # PER-LAYER DREAMS (streams): multipliers on the dream-KL gradient reaching each part, (emb, b0, b1, ...), e.g.
    dream_steer: float = 0.0  # DRIFT-STEERED DREAMS (streams): per-domain weight on the dream KL = (EMA of that domain's KL on its FRESH
    shunt_lazy: bool = False  # SPEED A5 - shunt = live weights - visit-start copy, formed only when it is needed (merges), instead of
    buffer_batches: int = 4  # prior-task examples kept for the forgetting signal


@dataclass
class InferenceConfig:
    """Sleep inference, fast store, closed-form edits, wake distillation, and episodic/keyed memory."""
    inf_on: bool = False  # cg20 OFFLINE INFERENCE IN SLEEP: probes planted in the text, a sentence store (real text in real passes, VERIFIED
    inf_hops3: float = 0.33  # share of three-hop probe chains
    inf_plant_k: int = 6  # copies of each probe fact sentence per pass in its domain's text
    inf_store_cap: int = 200000  # sentences kept (only sentences with >= 2 candidate names)
    inf_df: int = 40  # a name is 'rare' (bridge / partner) if seen in at most this many windows
    inf_maxfan: int = 6  # ABSTAIN: a bridge with more partners than this is a hub and gives no conclusions
    inf_budget: int = 600  # conclusions per sleep
    inf_steps: int = 60  # consolidation steps per sleep (conclusions planted alone into kept verified windows)
    inf_rows: int = 16  # rows per step
    inf_rowlen: int = 256  # bytes per consolidation row (conclusions need little context; 4x cheaper than full windows)
    inf_lr: float = 0.1  # lr multiplier
    inf_target: int = 30  # a conclusion is rehearsed until it has been in this many consolidation rows
    inf_mix: float = 0.5  # share of conclusion rows (the rest: anchor windows, interleaving)
    inf_anchor_w: float = 1.0  # weight of the anchors' KL to the frozen pre-sleep model
    inf_cons: str = 'w'  # cg20h: 'w' consolidate into the weights (Adam, KL anchors) | 'mem' into a FAST STORE: sparse error-memory corrector on t
    inf_mem_dx: int = 4096  # fast store: expansion units
    inf_mem_act: float = 0.02  # fast store: share of units active per position
    inf_mem_beta: float = 0.5  # fast store: delta-rule write strength
    inf_mem_gain: float = 1.0  # fast store: logit gain of the correction
    inf_mem_nofill: float = 0.5  # fast store: share of conclusion rows written with no context before them
    inf_name_mem: int = 1  # 10 Nov NAME MEMORY (inference.namemem; on by default): one entry per fact beside the weights, two-part key
    inf_nm_max: int = 384  # name memory: most entries (newest conclusions up to half, then newest recorded facts)
    inf_nm_selfc: float = 1.0  # name memory: self-contrast weight when fitting values
    inf_nm_min_seen: int = 2  # name memory: a recorded fact must have been seen in at least this many sentences (most seen first)
    inf_nm_assoc: float = 0.0  # 1 Dec kra67: >0 = a name-memory / question-pool fact must be seen together >= this x the chance count df(A) df(B) / wind
    inf_nm_trace: int = 0  # 1 Dec kra67b READOUT: where each planted probe fact drops out of the name memory (not recorded / name or relation reject
    inf_nm_pairseen: int = 0  # 1 Dec kra67d: rank name-memory facts by the sightings of the name PAIR over every relation phrase linking them (a plante
    inf_nm_rank_oe: int = 0  # 2 Dec kra68: 1 = name-memory facts ranked by sightings / (c + chance sightings from the names window counts), c = median
    inf_nm_min_entries: int = 32  # name memory: stays off until it holds this many facts (its slot gate needs material)
    inf_nm_value: str = 'hidden'  # name memory: 'hidden' (default) = a fitted change to the edited layer's output; 'logit' = the stored answer
    inf_nm_margin: float = 1.0  # name memory, logit value: margin in nats
    inf_carry: float = 0.0  # 10 Nov CARRY THE SUBJECT (inference.carry; off): weight of an auxiliary loss teaching the trunk to keep the latest name
    inf_carry_dist: int = 32  # carry: bytes after a name that are trained
    inf_carry_n: int = 128  # carry: sampled bytes per batch
    inf_carry_tau: float = 0.1  # carry: InfoNCE temperature
    inf_carry_dim: int = 128  # carry: projection size
    inf_carry_every: int = 1  # carry: apply the loss every this many training steps
    inf_distill: int = 0  # 10 Nov DISTILLATION IN SLEEP (inference.distill; off): the name memory's facts taught to the trunk's blocks each sleep i
    inf_distill_steps: int = 40  # distillation: steps per sleep
    inf_distill_rows: int = 16  # distillation: questions per step
    inf_distill_lr: float = 0.01  # distillation: learning rate as a multiple of lr (first dose; then a third, a ninth if over the brake; GPU 10 Nov: x0.03 
    inf_distill_merge: int = 0  # 9 Dec kra94 (needs inf_distill): FAST COPY + WEIGHT MERGE - train once at the full dose, then move the trunk a share a
    inf_distill_anchor: float = 1.0  # distillation: weight of the anchor KL on stored sentences
    inf_distill_arows: int = 16  # distillation: anchor rows per step
    inf_distill_wake: float = 0.25  # 10 Nov INTERLEAVED DISTILLATION (on by default from 11 Nov; 0 = off): weight of a few question rows about stored facts a
    inf_distill_wake_rows: int = 4  # interleaved distillation: question rows per training step
    inf_distill_wake_aklrows: int = 0  # 17 Nov: anchor rows per step (0 = inf_distill_wake_rows)
    inf_distill_wake_aklall: int = 0  # 17 Nov: 1 = the soft anchor over EVERY old slot each step (replay across domains), not one random slot
    inf_distill_wake_aklcache: int = 32  # 17 Nov: stored real sentences per slot in the anchor cache
    inf_distill_wake_aklslot: int = -1  # 17 Nov: the slot (domain) the taught facts compete with (Wikipedia = 1), weighted by inf_distill_wake_aklfw in the ancho
    inf_distill_wake_aklfw: float = 1.0
    inf_distill_wake_decay: float = 1.0  # 17 Nov: the question rows' weight x decay^(visit - inf_distill_wake_decay_from) in later visits
    inf_distill_wake_decay_from: int = 2
    inf_distill_wake_decay_min: float = 0.0  # 18 Nov: FLOOR on that decay (0 = none). GPU kcr2: facts recalled 0.81 at visits 4-5 -> 0.67 at visit 7, when the decay r
    inf_distill_wake_concboost: int = 0  # 17 Nov (queue 49): 1 = conclusion rows (not facts, not refusals) sampled x 1/(the decay at this visit); the budget uncha
    inf_distill_wake_params: str = 'mlp_out'  # 11 Nov: 'mlp_out' = only the blocks' mlp_out weights take the question gradient ('' = every parameter)
    inf_distill_wake_proj: int = 0  # 11 Nov: 1 = ANCHOR PROJECTION (A-GEM): the question gradient's component that would raise next-byte loss on
    inf_distill_readonly: int = 0  # 11 Nov CONTROL: 1 = the question pool, the never-taught split and every distillation readout as usual, but no question r
    inf_distill_pool_max: int = 2000  # 11 Nov CAPACITY: >0 = the question pool takes up to this many facts and conclusions from the store (0 = the name memory'
    inf_distill_conc22: int = 1  # 11 Nov READOUT: conclusions taught vs never taught x closed-form edits in place vs subtracted (+ never taught with both 
    inf_distill_ever: int = 256  # 11 Nov READOUT: recall over a stable sample of every fact EVER taught (and control ever held), by still/left the pool an
    inf_distill_wake_ondream: int = 0  # 11 Nov: 1 = question rows only on steps that also train on dream rows, weight x the dream interval (same dose)
    inf_distill_wake_akl_fix: int = 0  # 9 Dec kra95 FIXED ANCHOR: the soft anchor's targets per slot frozen at the first sleep that caches the slot (not refresh
    inf_distill_wake_akl: float = 0.0  # 11 Nov: >0 = SOFT ANCHOR: + this x KL(the model at the last sleep || now) on stored real sentences of old slots
    inf_distill_repair: int = 0  # 11 Nov: >0 = REPAIR REPLAY at each sleep: this many steps of that KL on the old slots (previous sleep's predictions)
    inf_distill_repair_lr: float = 0.1  # its Adam lr = cfg.lr x this
    inf_distill_wake_spaced: int = 0  # 11 Nov: 1 = SPACED REHEARSAL: facts answered in a taught wording at a sleep sampled 1/interval (doubling to 16)
    inf_distill_opalg: int = 0  # 11 Nov READOUT: OPERATOR ALGEBRA on the rule world - relation operators on the trunk's name codes compose? discover the 
    inf_distill_relmod: int = 0  # 11 Nov READOUT (step 3): RELATIONAL MODULE - N training steps of free name codes + relation operators on the reader's fa
    inf_rm_hubguard: int = 0  # 1 Dec kra67: the relational module never merges a HUB relation (one that matches two relations that do not match each ot
    inf_rm_maxrel: int = 24  # 1 Dec kra67b: the relational module keeps this many relations (largest first; kra66-B / kra67a GPU hit 24 with byte name
    inf_distill_relmod_write: int = 0  # 11 Nov STEP 4 (ONE MODEL CHANGE): 1 = the relational module's written facts (rule verified 0.9+, stored premises) join t
    inf_reader_chunk: int = 0  # 11 Nov FAST SEQUENCE CHANNEL READER: 1 = online counts of the text read; frames = common word sequences, fillers = what 
    inf_reader_chunk_k: int = 300  # the K most frequent word types are frame material
    inf_reader_chunk_skip: int = 3  # records between fillers up to this many apart
    inf_reader_chunk_gap: int = 12  # frames up to this many tokens
    inf_reader_chunk_cap: int = 1000000  # bound on each count table and on the record's keys
    inf_reader_gold: int = 1  # 11 Nov READOUT (with inf_bench): the evidence record(s) scored against the benchmark's gold relations each sleep
    inf_rw_nosleep: int = 0  # 12 Nov: 1 = the sleep layer never concludes the rule world's two-hop pairs (held out like inf_kgx_hold): composites reac
    inf_distill_relmod_write_ctl: float = 0.0  # 12 Nov POWERED STEP 4: > 0 = this share of the relational module's written facts held back (own hash) instead of the gen
    inf_distill_relmod_ctl_tail: int = 0  # 18 Nov: 1 = the held-back share is drawn BY ANSWER (relation, C): every composite with the same answer (a family's grand
    inf_rule_world_premk: int = 1  # 21 Nov kra25 (MODEL CHANGE when > 1): rule-world premises (child of / supervised by) planted this many times as often
    inf_rule_world_chainplant: int = 0  # 21 Nov kra23 ROUTE B (MODEL CHANGE when 1): planted rule-world composites written with their bridge, 'X is a grandchild 
    inf_rule_world_align: float = 0.0  # 22 Nov kra30 (MODEL CHANGE when > 0): JEPA step-2 alignment on planted arrow chains, in the question-row step (distill.d
    inf_distill_gate_min: float = 0.0  # 22 Nov: a floor on the gate's calibrated threshold (the visit-1 calibration gave 0.12-0.13 -> never-read 0.40-0.51 at vi
    inf_jd_reg: str = 'sigreg'  # 22 Nov: the LeJEPA dream selector's regulariser - 'sigreg' (as before) or 'svreg' (variance floor on random projections)
    inf_rchain: int = 0  # 22 Nov (MODEL CHANGE when 1) REAL-TEXT CHAINS (inference/realchain.py): containment chains from the distant records; pre
    inf_rchain_loc: int = 1  # bridge and end must be places (automatic type LOC): 'in' also catches dates ('Paris in 1771'); 2 (8 Dec kra90c) = LABEL-
    inf_rchain_arrowprem: int = 0  # 22 Nov: each real-text premise also taught this many times as 'B > C.'
    inf_rchain_crel: str = ''  # 22 Nov: the composite's own relation ('is within'); empty = 'in', the same prompt as first premises worded 'in' (kra32: 
    inf_rchain_oracle: str = ''  # only records whose pair carries one of these gold relations (e.g. 'P131,P17,P30,P361'; an oracle reader); empty = the re
    inf_rchain_ntr: int = 400  # taught chains (at most)
    inf_rchain_test: int = 150  # test chains (at most)
    inf_rchain_testq: float = 0.3  # share of bridges held out
    inf_rchain_frames: int = 2  # premise wordings (1-3)
    inf_rchain_rows: int = 8  # rows a question-row step (half premises, half chains)
    inf_rchain_w: float = 1.0  # weight of their loss
    inf_rchain_align_step: int = 2  # 3 = align step 1 too ('A is within ' ~ 'A <w1> ')
    inf_rchain_align: float = 0.0  # JEPA step-2 alignment weight ('A in B > ' ~ 'B <w2> ')
    inf_align_mode: str = 'cos'  # 22 Nov: JEPA step-2 alignment loss for the rule world and real-text chains: cos | nce (contrastive, best in synthetic) |
    inf_rchain_paraw: int = 0  # 22 Nov kra38: real-text premises also taught in N paraphrased containment wordings ('A is located in B.', ...; never the
    inf_rchain_s1frame: int = 0  # 22 Nov kra41: first real-text premises also taught in the chain's step-1 context, 'A is within ' -> 'B >' (N copies)
    inf_rule_world_align_step: int = 2  # 22 Nov kra31: 3 = align STEP 1 too ('A r2 ' ~ 'A r1 '); synthetic, one wording: 0.15-0.19 -> 0.50-0.68
    inf_rule_world_premarrow: int = 0  # 22 Nov (MODEL CHANGE when > 0): each rule-world premise also planted this many times as 'M > Z.' (the chain's step-2 con
    inf_rule_world_premw: int = 0  # 21 Nov kra28 (MODEL CHANGE when > 1): rule-world premises planted in this many wordings (knowledge augmentation; probes.
    inf_rule_world_pure: float = 0.0  # 18 Nov: share of rule-world families / charts with NO composite planted (pure test families; readout RELATIONAL MODULE W
    inf_rule_world: int = 12  # 11 Nov RULE WORLD (on): N families and N org charts whose facts obey composition rules (grandchild = child o child, skip
    inf_rollout: int = 0  # 19 Dec kra153 ROLLOUT ROUTE (evaluated each sleep, nothing written): one-hop predictor over the trunk's name codes, two 
    inf_rollout_gate: float = 0.25
    inf_rollout_max: int = 0  # 19 Dec kra154: train P for at least inf_rollout steps, then until the loss EMA < inf_rollout_stop, at most this many
    inf_rollout_stop: float = 0.0
    inf_rollout_narrow_train: int = 0  # kra154: train P over each relation's recorded answers (as the test), not all names
    inf_rollout_margin: float = 0.0  # kra154: also require the first hop's margin over the runner-up
    inf_rollout_subj: int = 0  # 19 Dec kra155: answer only when each hop starts from a name recorded as a subject of that relation (never-read names abs
    inf_rollout_ctx: int = 0  # 19 Dec kra157 GENERALISATION DIAGNOSTIC (readout only, with inf_rollout): >0 = up to this many read sentences per name b
    inf_rollout_ctx_rotx: float = 1.0  # kra157b: rotation operator step cap x this (and lr x3 when > 1); visit 3-4 runs hit the cap with loss 0.35-0.74
    inf_rollout_ctx_2hop: int = 0  # kra157b: TWO HOPS over the reading codes (A -> B snapped -> C), chains split by premises taught / only read
    inf_rollout_gkey: int = 0  # 20 Dec kra158 GENERIC KEY + FAST WEIGHTS (readout, with inf_rollout_ctx): key = the trunk's state at the name (aligned),
    inf_rollout_gkey_D: int = 4096  # expanded key size
    inf_rollout_gkey_k: int = 32  # active units per key
    inf_rollout_gkey_beta: float = 0.5  # delta-rule write rate (synthetic check: 1.0 recall 0.62, never-read open 0.33; 0.5: 0.93, 0.05)
    inf_rollout_gkey_centre: int = 1  # kra158b: remove the codes' shared direction before keying (else every name hits the same sparse rows)
    inf_rollout_gkey_sweep: str = ''  # kra158c: extra write rates to compare, e.g. '0.1,0.02,0' (0 = Hebbian sum); readout only
    inf_rollout_gkey_dump: str = ''  # kra158d: path prefix; saves the generic-key readout inputs per visit for offline work (local only)
    inf_rollout_gkey_attn: int = 1  # kra158e: EPISODIC read: keep every mention (learned key, whitened value) and read by attention over the keys (offline: r
    inf_rollout_gkey_tau: float = 0.02  # attention temperature
    inf_rollout_gkey_vf: float = 1.0  # kra160: whitening keeps the principal directions carrying this share of the variance (1.0 = all, as tested locally)
    inf_rollout_gkey_vfsweep: str = ''  # kra160: extra shares to report (answers and familiarity per setting), e.g. '0.99,0.95'
    inf_rollout_gkey_dump_all: int = 0  # with inf_rollout_gkey_dump: also save every position's state, byte and surprise for this many read sentences (offline wr
    inf_epi: int = 0  # 20 Dec kra159 EPISODIC MEMORY IN THE FORWARD PASS (readout, with inf_rollout_ctx): episodes at write positions of stored
    inf_epi_n: int = 30000  # most recent stored sentences written
    inf_epi_win: int = 6  # window bytes for keys
    inf_epi_write: str = 'wordend'  # write positions: 'wordend' (before a space or punctuation byte), 'units' (ends of the byte-name reader's
    inf_epi_modes: str = ''  # several write modes reported side by side, e.g. 'wordend,units,learned' (default: inf_epi_write)
    inf_epi_cmax: int = 64  # a window seen more often than this is common (not a query; not a key-map positive)
    inf_epi_tau: float = 0.02  # attention temperature
    inf_epi_fam: float = 0.95  # familiarity: cosine of re-read windows
    inf_epi_vf: float = 1.0  # whitening: share of variance kept
    inf_epi_steps: int = 600  # key-map InfoNCE steps
    inf_epi_fit: int = 800  # adapter steps on taught facts
    inf_epi_hid: int = 256  # kra159b: adapter hidden width (0 = linear)
    inf_epi_keep: float = 1.0  # kra159c: weight of keep rows (stored sentences: the read must not change the prediction)
    inf_epi_unk: float = 1.0  # kra159d: an unknown span makes the memory abstain only if the trunk's surprise at it reaches this (nats per byte)
    inf_distill_read_recall: float = 0.0  # kra162 STEP 2: share of open-book rows whose source is what the generic memory RECALLS for the question
    inf_distill_read_recall_check: int = 0  # kra163e CHECKED RECALL: 1 = the recall is a row's source only when it holds the answer; otherwise (and where the
    inf_distill_read_recall_on: int = 0  # keep the memory built in the sleep readout for the next wake (needed by inf_distill_read_recall)
    inf_epi_persist_mode: str = 'names'  # which write gate's memory is kept
    inf_epi_query_from_span: int = 0  # kra163j: the memory's contextual query re-read from the chosen name onwards (a frame before the name no longer
    inf_epi_pointer: int = 0  # kra163i THE POINTER AS THE MEMORY'S ANSWER PATH: attention from the question over the recalled sentence's bytes
    inf_epi_pointer_n: int = 800  # taught facts per fit
    inf_epi_pointer_steps: int = 400  # steps per fit (warm or new)
    inf_epi_drift_readout: int = 0  # kra163i KEY DRIFT readout: the previous memory's span keys re-read by today's trunk, raw / rotation / ridge linear map
    inf_epi_realign_ridge: float = 0.1  # ridge of the linear map
    inf_epi_pointer_swap: float = 0.0  # kra165b: + name-swapped copies of the pointer's training items (share of the items; the answer exists only in the contex
    inf_epi_pointer_shortcut: int = 0  # kra165b SHORTCUT TEST readout: pointer answer start found as read vs with the answer / the subject swapped for fresh nam
    inf_epi_realign: int = 0  # kra165 LIVE RE-ALIGNMENT of the familiarity gate during the wake: ridge map (top inf_epi_realign_dims whitened direction
    inf_epi_realign_dims: int = 256
    inf_epi_realign_n: int = 1500
    inf_epi_realign_every: int = 4000  # refit after this many queried questions
    inf_epi_realign_recall: int = 0  # kra165c RECALL RE-ALIGNMENT: the contextual query state mapped to the old trunk's raw space (ridge from the new
    inf_epi_pointer_self: float = 0.0  # kra165c SELF-MADE POINTER QUESTIONS: + this share (of the taught items) of stored sentences 'A r B.' asked as
    inf_epi_pointer_wake: int = 0  # kra165c WAKE POINTER REFRESH: re-fit the pointer on today's trunk states at every re-alignment refit
    inf_epi_pointer_wake_steps: int = 100  # steps per refresh
    inf_epi_recall_k: int = 1  # kra165c TOP-K RECALL: the pointer reads the k best distinct recalled sentences joined (best last); 1 = the top one
    inf_epi_recall_sep: int = 0  # kra165d SEPARATE READING: the k recalled sentences read one at a time, the pointer's most confident one wins (training: 
    inf_epi_pointer_negs: int = 0  # kra165e: pointer training with the OTHER recalled sentences as negatives (one softmax over every recalled sentence)
    inf_epi_rt_cloze: int = 0  # kra165e readout: REAL-TEXT CLOZE on held-back Re-DocRED sentences read once (first name -> last name, same wording)
    inf_epi_rt_cloze_n: int = 300
    inf_epi_rt2: int = 0  # kra165i readout: REAL-TEXT CLOZE STAGE 2 - gold entity mentions as question and answer (every type), SQuAD EM / F1, by t
    inf_epi_rt2_n: int = 400
    inf_epi_retain_floor_max: float = 0.0  # kra165j PAIR CAP: the pair floor only fills spare room - span floor + pairs at most this share of the room (the span flo
    inf_epi_retain_used: int = 0  # kra165j: sentences with verified use are kept before the floors
    inf_epi_fam_null: str = 'anagram'  # kra165j: the adaptive familiarity cut's null - 'anagram' (kra165h) or 'splice' (two stored name spans joined: harder, la
    inf_epi_fam_cap: float = 1.0  # kra165j: ceiling on the adaptive familiarity cut (1.0 = none; never below the base cut)
    inf_wf_dream: int = 0  # kra165j WORD-FREE DREAMS: byte-reader tokens / names in the dream-pair TF-IDF, the JEPA judge's hard negatives and the n
    inf_epi_rt3: int = 0  # kra165k readout: REAL-TEXT STAGE 3 - paraphrased gold-relation questions, a BM25 retrieval baseline, how stage-2 answers
    inf_epi_unk_tok: int = 0  # kra165l: a byte-reader token (4+ bytes) never counted in anything read makes the memory abstain, as an unknown name span
    inf_epi_recall_lex: float = 0.0  # kra165m HYBRID RECALL: weight of BM25 over byte-reader tokens (scaled to the question's best = 1) in the recall re-rank,
    inf_epi_recall_lex_m: int = 8
    inf_epi_ans_join: int = 0  # kra165m WHOLE-NAME ANSWERS: the pointer's name span joined with the following ones across the byte reader's inner separa
    inf_epi_ptr_nstart: int = 0  # kra165n NAME-START POINTER: the pointer chooses only among positions where the byte reader's name spans start (training:
    inf_epi_ans_join_rec: int = 0  # kra165o: the whole-name join goes on only while the longer name occurs as a unit in another stored sentence
    inf_epi_ans_join_rare: int = 0  # kra165p: the join also goes on when the next name span is itself rare (reads within the byte reader's rarity limit)
    inf_epi_ans_learned_sep: int = 0  # kra165p: the pointer's fallback answer ends at the byte reader's learned separators, not at a fixed '.', ',' or ';'
    inf_epi_query_fast: int = 0  # kra165q SPEED: the memory query's per-span values copied to the host once per question (identical values)
    inf_epi_ptr_tokstart: int = 0  # kra165r TOKEN-START POINTER: with inf_epi_ptr_nstart, the pointer may also choose the start of ANY byte-reader token (a 
    inf_bytes_sep_class: float = 0.0  # kra165r SEPARATOR CLASS TEST: a NEW learned separator mostly (share >= this) inside runs of 3+ bytes of its own learned
    inf_bytes_sep_prov: int = 0  # kra165v SHORTLIST AND REASSESS for separators found only by description length: 1 = a NEW one (not found by edge
    inf_bytes_sep_class_v1: int = 0  # kra165v VISIT-1 CLASS TEST: 1 = the separator class test also runs at the FIRST lexicon refresh (no separators learned
    inf_epi_realign_pre_hold: int = 0  # kra165r PRECOMPUTE SPEED: the step-2 precompute (every pool question recalled once, the trunk unchanged) keeps one
    inf_epi_lattice: int = 0  # kra165t LEARNED START SHORTLIST + END CHOOSER: the pointer chooses among the top inf_epi_lattice_k token starts of a lea
    inf_epi_lattice_k: int = 8
    inf_epi_lattice_n: int = 3000
    inf_epi_ptr_align: int = 0  # kra168 QUESTION ALIGNMENT: 1 = the pointer adds a learned term per start position: log(1 + bytes of the question ending 
    inf_epi_ptr_align_subj: int = 0  # kra168b SUBJECT ANCHORING: 1 = two more learned alignment features - nearness after the question's own name span in the
    inf_epi_ptr_wide: int = 0  # kra168c WIDER CANDIDATE STARTS: 1 = token starts within 160 bytes after the question's own name span may start the answe
    inf_epi_ptr_joint: int = 0  # kra168 JOINT ANSWER SCORING: 1 = one softmax over every position of every recalled sentence; the top positions' answers
    inf_epi_ptr_joint_k: int = 8  # with the same string summed; the answer is the most probable string (its probability kept for calibration readouts)
    inf_epi_selfteach: int = 0  # kra166 SELF-TEACHING AND GRADUATION: 1 = each sleep the model quizzes itself on facts it has only read (cloze from a sto
    inf_epi_selfteach_n: int = 300  # new facts quizzed each sleep
    inf_epi_selfteach_cap: int = 900  # facts tracked across sleeps (the most recent kept)
    inf_epi_selfteach_rows: int = 8  # practice rows per question-row step
    inf_epi_selfteach_w: float = 0.5  # their weight
    inf_epi_selfteach_grad: int = 2  # sleeps running the trunk alone must be right to graduate
    inf_exc_train: int = 0  # kra172 SLEEP EXCITATION (MODEL CHANGE): each sleep, rows from route J's recorded chains go to the next wake - EXCITATION
    inf_exc_mode: str = 'split'  # kra172: 'split' = arms by rule (hash), 'all_e' / 'all_c' = every rule one arm (for a two-run comparison)
    inf_exc_k: int = 4  # kra172: counterfactual edits per training chain each sleep
    inf_exc_rows: int = 8  # kra172: rows per wake step
    inf_exc_w: float = 0.5  # kra172: their weight
    inf_exc_clean: int = 0  # kra172c: 1 = the edited bridges split by hash (rows never use a test bridge) - the clean trunk-alone test
    inf_exc_ctx: int = 0  # kra172c: 1 = the true premises also trained after another recorded fact (many contexts), as many rows as the excitation 
    inf_kmc_rulej_hop3: int = 0  # kra173 READOUT: route J's first-hop operator iterated three steps (clean-up to the nearest recorded name between steps v
    inf_gist: int = 0  # kra173 GIST JEPA (MODEL CHANGE): rank-k latent predictor per relation on the trunk's name codes, noisy input, InfoNCE; t
    inf_gist_k: int = 32  # kra173: predictor rank (offline: rank 32 + noise 0.83 direct on new people)
    inf_gist_shared: int = 0  # kra184 (MODEL CHANGE): > 0 = ONE shared basis of this rank for every relation, each relation a coefficient vector (offli
    inf_kp_readout: int = 0  # kra184 READOUT (with inf_premises): known pairs teach wordings on real prose - distant-set facts as the memory stand-in,
    inf_kp_kmin: int = 5  # kra184: known pairs a wording needs under one relation
    inf_kp_pur: float = 0.8  # kra184: share of the wording's known pairs that must be that relation's
    inf_kp_tb: float = 0.5  # kra184: byte-trigram Jaccard for merging an unlearned wording into a learned one
    inf_kp_keys: str = '0,6,tw,cw'  # kra184: wording keys tried - 0 = the whole span between the names, n = its last n bytes, tw = both name types + the last
    inf_xs_readout: int = 0  # kra185 READOUT (with inf_premises): cross-sentence reading - article subject / pronoun / adjacent-sentence records, raw 
    inf_st_readout: int = 0  # kra185 READOUT (with inf_premises): self-trained extractor on real prose - naive Bayes over bytes + learned classes, tra
    inf_st_tau: float = 0.95  # kra185: classifier write threshold
    inf_st_rounds: int = 3  # kra185: benchmark documents arrive in this many chunks (sleeps)
    inf_st_cap: int = 200000  # kra185: at most this many labelled memory records
    inf_tv_readout: int = 0  # kra185 READOUT (with inf_premises): two-view relation encoder - label-free InfoNCE on name pairs met in 2+ wordings, kNN
    inf_tv_dim: int = 32768  # kra185: hashed byte-trigram features
    inf_tv_steps: int = 400  # kra185: InfoNCE steps (batch 256, CPU)
    inf_tv_gate: int = 0  # kra186 READOUT (with inf_tv_readout): an extra arm - the learned (JEPA) choice kept only when it is among the raw byte-t
    inf_xc_readout: int = 0  # kra186 READOUT (with inf_premises): cross-sentence pairs - context level (are they related) x structure level (which rel
    inf_xc_cap: int = 300000  # kra186: at most this many labelled cross-sentence training pairs (and as many NONE) from the distant set
    inf_xc_docs: int = 100000  # kra186: distant documents read for the cross-sentence training counts
    inf_premises_score_readout: int = 0  # kra187 SPEED: >0 and inf_rti_policy random - the trunk scores only this many new distant records (surprise readout); the
    inf_rollout_ctx_every: int = 1  # kra187 SPEED: the generalisation diagnostic (kra157, readout only; 569 s a full sleep on GPU kra182) runs at every Nth f
    inf_epi_cloze_lean_every: int = 1  # kra187 SPEED: the real-text cloze readouts in LEAN sleeps run every Nth lean sleep (0 = never; full sleeps still run the
    inf_belief_familiar: int = 0  # kra188: the system answer path says PROBABLY only about a subject the reader has recorded facts for (GPU kra186 visit 3:
    inf_epi_hop2_free: int = 0  # kra189: free the memory two-step tier's closure when a new episodic memory is built; the tier then answers in the same s
    inf_kmc_rulej_adopt_keep: float = -1.0  # kra189: >= 0 - an ADOPTED rule is kept while the same program stays right on at least this share (hysteresis; adoption s
    inf_trunk_vc: float = 0.0  # 27 Dec kra190 MODEL CHANGE: weight of the word-free TRUNK VARIANCE/COVARIANCE term on real-text byte spans (inference.tr
    inf_trunk_vc_span: int = 32  # kra190: bytes per pooled span
    inf_trunk_vc_after: float = -1.0  # kra190: >= 0 - the trunk variance/covariance weight from visit 2 on (critical period); -1 = inf_trunk_vc throughout
    inf_trunk_span: float = 0.0  # 28 Dec kra192 STAGE 1 MODEL CHANGE: weight of the trunk SPAN JEPA (inference.trunk_vc.span_jepa; 0 = off)
    inf_trunk_span_rows: float = 0.25  # kra192: share of the real rows given the masked pass
    inf_trunk_span_len: int = 16  # kra192: bytes masked
    inf_trunk_span_gap: int = 4  # kra192: the predicting state sits this many bytes after the span
    inf_trunk_span_byte: int = 95  # kra192: the mask byte ('_')
    inf_trunk_span_lr: float = 0.0003  # kra192: the predictor head's own Adam rate
    inf_trunk_span_after: float = -1.0  # 28 Dec kra195: >= 0 = the span JEPA weight after visit 1 (a critical period; -1 = inf_trunk_span throughout)
    inf_trunk_ref: float = 0.0  # 29 Dec kra197 MODEL CHANGE when > 0: weight of the trunk REFERENT JEPA (inference.trunk_vc.ref_jepa): a later exact byte
    inf_trunk_ref_rows: float = 0.125  # kra197: share of the real rows given the masked pass (an eighth, as the span JEPA after the kra193 memory warning)
    inf_trunk_ref_len: int = 8  # kra197: bytes of a repeat (the mention)
    inf_trunk_ref_gap: int = 4  # kra197: the predicting state sits this many bytes after the masked repeat
    inf_trunk_ref_lr: float = 0.0003  # kra197: the predictor head's own Adam rate
    inf_trunk_ref_behave: int = 0  # 29 Dec kra197 READOUT: behavioural minimal pairs - does the trunk's next-byte prediction move with who is meant (descrip
    inf_trunk_ref_behave_n: int = 200  # kra197: pairs per kind
    inf_kmc_rulej_null_shuffles: int = 1  # kra191: > 1 - the rule-adoption null averages this many shuffles; below 20 examples a rule must beat the worst shuffle b
    inf_epi_recall_free: int = 0  # kra190 MEMORY: 1 = after the wake-start precompute (every pool question recalled once), the episodic memory's GPU scope 
    inf_gist_noise: float = 0.5  # kra173: input noise (relative norm on the unit code)
    inf_gist_w: float = 0.1  # kra173: weight of the gist loss in the wake
    inf_gist_rows: int = 16  # kra173: recorded facts per wake step
    inf_gist_tau: float = 0.1  # kra173: InfoNCE temperature
    inf_gist_lr: float = 0.001  # kra173: the predictor's own Adam learning rate
    inf_mix_jdfinal_unc: int = 0  # kra173 DREAM CHOICE BY UNCERTAINTY: the k dreamed per cue = the k least sure (predictive entropy) of the cue's top N (0 
    inf_epi_trunk_end_pick: int = 0  # kra173 TRUNK END PICK (MODEL CHANGE, answer path): the chosen start's answer ends where the trunk puts its end mark (kra
    inf_exc_ctx_all: int = 0  # kra174: many-context premise rows over EVERY recorded fact (not only the dreamed chains' subjects)
    inf_exc_ctx_n: int = 600  # kra174: many-context rows per sleep in inf_exc_mode 'ctx_only' (no counterfactual rows)
    inf_gist_mdl: int = 0  # kra174 MDL GATE: a held-out share of each relation's facts never trains the gist; bits per held fact gist vs store; a re
    inf_gist_hold: float = 0.2  # kra174: the held-out share (by hash of subject and relation)
    inf_exc_ctx_para: float = 0.0  # kra175: share of the many-context rows asked in another phrasing the relational module merged with the fact's relation
    inf_kmc_rulej_zema_align: int = 0  # kra175: last sleep's route J anchor codes moved into today's code space by a ridge map before smoothing
    inf_chain_answer: int = 0  # kra175: readout of the chaining answer path (familiar subjects only, clean-up margin, MDL gate fail-closed)
    inf_chain_answer_m: str = '0,0.02,0.05,0.1'  # kra175: clean-up margins reported by that readout
    inf_chain_answer_live_m: float = 0.0  # kra177: the chained answer joins the combined rule-world answer (after route J and step by step) when its clean-up margi
    inf_gist_centre: int = 0  # kra175: the gist's codes centred like route J's (minus the mean over the recorded names)
    inf_gist_noise_read: float = 0.0  # kra175: extra noise of this size INSIDE the gist predictor's read subspace (offline level 0.58)
    inf_gist_bank: int = 0  # kra175: every recorded name's code (the sleep's, no gradient) as extra negatives in the gist's wake loss
    inf_gist_comp_share: float = 0.0  # kra175: share of the gist's wake rows drawn from composite relations
    inf_gist_bank_centre: int = 0  # kra176b: raw bank codes centred on their own mean, live codes on a running live mean (a shared shift no longer beats a s
    inf_gist_hardneg: int = 0  # kra176b: this many other recorded answers of the batch's relations added as live hard negatives each gist step
    inf_gist_gate_strikes: int = 2  # kra176b: MDL strikes before a relation goes STORE ONLY and leaves the gist's training (1 = from the first judgement)
    inf_gist_stopgrad: int = 0  # kra177: no gradient into the gist's answer / negative codes (only the subject side shapes the trunk)
    inf_gist_sleepfit: int = 0  # kra177: predictor-only steps each sleep on frozen codes of every recorded name (0 = off)
    inf_gist_chain: int = 0  # kra177: composites with a rule route J found predicted by the single-hop predictors applied twice (no snap)
    inf_epi_fast: int = 0  # kra177: faster episodic memory build - batched span keys, length-sorted passes, no discarded segmentation (same results)
    inf_epi_timing: int = 0  # kra177: stage timings of the episodic memory build (readout)
    inf_vec_reads: int = 0  # kra178: per-row reads of a batch's logits copied to the CPU once per batch (same tensor ops, bit-identical values)
    inf_epi_bs: int = 32  # kra179: rows per trunk pass in the episodic readers (greedy answers, pointer features, end pick, answer bits); right pad
    inf_mem_twostep_tier: int = 0  # kra182 MEMORY TWO STEPS tier (readout): the combined rule-world answer asks the episodic memory 'A r1' -> B, 'B r2' -> C
    inf_epi_query_fast2: int = 0  # kra179 FAST QUERY: the memory query's question pass, re-read pass, recall re-alignment states and BM25 rows on fast pass
    inf_kmc_rulej_beam: int = 0  # kra171 BRIDGE BEAM readout: route J's composite summed over the first hop's top-k bridges (vs one bridge / the latent gu
    inf_kmc_rulej_beam_t: float = 0.05  # kra171: the beam's softmax temperature over cosines
    inf_kmc_rulej_excite: int = 0  # kra169 WORLD-MODEL READOUT: consequence model W(A, B, rule) -> C trained on chains as read vs with counterfactual edits 
    inf_kmc_rulej_excite_steps: int = 1500  # kra169: training steps of each consequence model
    inf_kmc_rulej_resid: int = 0  # kra166b RESIDUAL ROUTE J readout: each relation as A + f_r(A) beside the direct operator, an inverse head, drift across 
    inf_epi_drift_plato: int = 0  # kra171b PLATO'S KEY readouts (arXiv 2612.33762): centred rotation + scale in the KEY DRIFT GRID; chained maps over two s
    inf_epi_shape_prior: int = 0  # kra172 TRUNK SHAPE PRIOR readout (paraphrases): + lam x log P_trunk(the candidate start's first byte | the question alon
    inf_epi_trunk_ends: int = 0  # kra172 TRUNK ENDS readout: candidate answer ends scored by the trunk reading 'sentence question answer.' (no new weights
    inf_epi_twostep_beam: int = 0  # kra171 TWO STEPS, BEAM readout: hop 1's top k answers (joint scoring) each ask hop 2, p1 x p2 summed by final string (0 
    inf_epi_softgate: int = 0  # kra171 SOFT FAMILIARITY GATE readout: no abstention before recall; confidence x g(surprise of the unknown span) >= t, vs
    inf_epi_softgate_s: float = 0.5  # kra171: the soft gate's sigmoid scale (nats per byte)
    inf_epi_ptr_mix: int = 0  # kra170 MIXTURE JOINT SCORING: P(answer) = sum over recalled sentences of P(sentence | question, the hybrid recall score 
    inf_epi_ptr_mix_t: float = 1.0  # kra170: the mixture temperature before the recall fit sets it
    inf_epi_ptr_subj_gate: int = 0  # kra172 GATED SUBJECT ANCHORING: the subject features off where the question's words match 4+ bytes in the context (GPU k
    inf_epi_ptr_bil: int = 1  # kra171c: 0 = ALIGNMENT-ONLY POINTER - the trunk's bilinear term dropped from the pointer score (training and answers)
    inf_epi_ptr_temp: int = 0  # kra170 LEARNED TEMPERATURE of the pointer's z-scored trunk term (z over n candidates is at most sqrt(n - 1))
    inf_epi_ptr_end: int = 0  # kra170 END POINTER: a learned end given the start (trunk states + boundary features, the rule end as a prior), trained o
    inf_epi_pointer_shift: float = 0.0  # kra170 SHIFTED WORDINGS: share of self-made pointer questions with the first unit dropped / another sentence before / th
    inf_epi_recall_fit: int = 0  # kra170 FITTED RECALL WEIGHTS: relation and BM25 weights + the mixture temperature, grid-searched each sleep on taught fa
    inf_epi_recall_fit_n: int = 800  # kra170: taught facts used by the recall fit
    inf_epi_ptr_fzcache: int = 0  # kra170 FEATURE CACHE: the pointer's trunk states reused across a sleep's readout variants (same answers, less time)
    inf_epi_selfteach_release_grad: int = 2  # kra168d: sleeps running the trunk alone must be right before a graduated fact is RELEASED (GPU kra168b: released after 2
    inf_epi_selfteach_release: int = 0  # kra166b: 1 = a graduated fact's sentence leaves the episodic memory (store item flagged 'epirel'; the store itself uncha
    inf_epi_lattice_nostart: int = 0  # kra165w: 1 = the learned START shortlist off (the pointer keeps the byte reader's name starts, as kra165o; GPU kra165v
    inf_epi_lattice_inv: int = 0  # kra165u WORD-FREE INVENTED ANSWERS for the lattice's swapped items: 0 = invented syllables (kra165t); 1 = new units
    inf_epi_qtime: int = 0  # kra165r QUERY TIMING readout: the step-2 precompute's time by stage of the memory query (device-synchronised)
    inf_epi_ans_unit: int = 0  # kra165r: an answer starting at a token that is not a name: the longest run of 1-4 tokens (inner separator between) that
    inf_epi_unk_tok_spans: int = 0  # kra165n: the never-read-token rule (when active) looks only at the tokens of the question's name spans
    inf_epi_recall_rel: float = 0.0  # kra165g RELATION-AWARE RECALL: among the top inf_epi_recall_rel_n candidates by the name key, re-rank by key
    inf_epi_recall_rel_n: int = 16
    inf_epi_pointer_batched: int = 0  # kra165h: the pointer's training steps in one padded pass (speed; same items and loss)
    inf_epi_fam_q: float = 0.0  # kra165h ADAPTIVE FAMILIARITY CUT: raised each build so anagrams of stored name spans pass at most this share
    inf_epi_retain_pairs: int = 0  # kra165h PAIR FLOOR in retention: also keep the best sentence of each neighbouring name-span pair
    inf_epi_pointer_self_recall: int = 0  # kra165d: self-made pointer questions read through the memory's own recall (top k, as at test time)
    inf_epi_pointer_steps_scale: int = 0  # kra165d: pointer steps in proportion to the items (inf_epi_pointer_steps per 800 items, not fewer)
    inf_mix_bymask: int = 0  # kra165d WORD-FREE MIXING MASK: shared units from the byte reader's tokens, not alphanumeric word runs
    inf_store_split_readout: int = 0  # kra165d readout: the store's sentence split by LEARNED boundaries (a separator / edge byte other than the
    inf_epi_wake_readout: int = 0  # kra165 MEMORY AFTER THE WAKE readout: the previous memory asked the same questions by the trunk the wake left behind (fi
    inf_epi_drift_grid: int = 0  # kra164c KEY DRIFT GRID readout: whitening depth x fitting anchors x map (none / rotation / ridge / rank-64 / MLP), span-
    inf_epi_drift_anchors: int = 24000  # anchors kept per key type when the grid is on (3000 otherwise)
    inf_epi_reading: int = 0  # kra163g READING FROM CONTEXT readout: decoding with the TRUE source sentence, decoding split by whether the recall
    inf_epi_retain: str = 'recent'  # kra163 RETENTION: which stored sentences the episodic memory is built from when they outnumber inf_epi_n:
    inf_epi_retain_lam: float = 1.0  # weight of the novelty tag against the use count
    inf_epi_use_decay: float = 0.7  # verified-use counts decay by this factor each sleep
    inf_epi_use_verify: int = 1  # count a recall as use only when the recalled sentence held the answer (check before strengthening)
    inf_epi_cmax_q: int = 512  # kra159b: a query span may match at most this many stored episodes
    inf_epi_lr: float = 0.003  # adapter rate
    inf_rollout_gkey_famh: int = 256  # familiarity key map: hidden width (0 = linear); trained with a margin so other names score low
    inf_rollout_gkey_famm: float = 0.4  # familiarity margin (offline: never-read open 0.10, AUC 0.97 vs 0.30, 0.91 with the content keys)
    inf_rollout_jepa: int = 0  # kra162 JEPA ROLLOUT readout (with inf_rollout_gkey attn): two hops as predict the object's key - recall - predict
    inf_rollout_jepa_chain: float = 0.3  # weight of the two-step term on taught chains
    inf_rollout_jepa_steps: int = 3000  # predictor steps
    inf_distill_lchain: int = 0  # 11 Nov READOUT: LATENT CHAINING - JEPA-style predictors over trunk name codes (P one-hop, Q learned composition), N trai
    inf_distill_bridge_syn: int = 0  # 11 Nov: 1 = bridge anchoring on the HELD-OUT chains only (inf_kgx_hold), half by hash, with one invented attribute each
    inf_distill_comp_probe: int = 0  # 11 Nov READOUT: COMPOSITION PROBE - N chains of taught facts (A-B, B-C) with no conclusion for A-C, asked 'A is connecte
    inf_distill_fu: int = 0  # 11 Nov FACT UNITS (neurogenesis): N > 0 = up to N new units per block at each sleep, one per new taught fact, keyed on i
    inf_distill_fu_max: int = 1024  # reserve of fact units per block
    inf_distill_fu_tau: float = 0.5  # cosine threshold: a unit fires where cos(MLP input, its key) > tau
    inf_distill_fu_q: float = 0.99  # per-unit threshold: this quantile of the unit's cosine on ordinary stored text (inputs centred)
    inf_distill_fu_g: float = 4.0  # initial gain (trained, >= 0)
    inf_distill_fu_lr: float = 3.0  # Adam lr of the fact units = cfg.lr x this
    inf_distill_ns_probe: int = 0  # 11 Nov READOUT: NULL SPACE PROBE - share of a question-row gradient inside the old domains' high-energy mlp_out input di
    inf_distill_bridge: int = 0  # 11 Nov BRIDGE ANCHORING: N > 0 = up to N shared descriptors (taught facts about the bridge, no chain partner) in both ho
    inf_distill_conc_ctl: int = 0  # 11 Nov: 1 = every conclusion held back from the question rows (composition test)
    inf_distill_pd_probe: int = 0  # 11 Nov READOUT: SOURCE IN CONTEXT - taught and never-taught facts answered without vs with their stored source sentence 
    inf_distill_wake_pd: int = 0  # 11 Nov PROMPT DISTILLATION (after Kujanpaa et al.): 1 = soft targets - the teacher (no gradient) reads the fact's stored
    inf_distill_read: float = 0.0  # 13 Dec kra125 READING CURRICULUM: share of wake question rows made OPEN-BOOK (the fact's own stored source sentence + an
    inf_distill_read_same: int = 0  # 14 Dec kra126: the reading curriculum's second sentence names the SAME subject (another fact's source), so the relation 
    inf_distill_read_swap: float = 0.0  # 14 Dec kra128 NAME-SWAPPED READING ROWS: this share of open-book rows gets fresh made-up names for the subject and the a
    inf_distill_read_varset: float = 0.0  # 14 Dec VARIATION SETS: this share of name-swapped rows also hold the same source sentence with OTHER fresh names (same f
    inf_distill_read_stage: int = 0  # 14 Dec STARTING SMALL: swapped rows' stages last this many question-row steps (0 source alone, 1 + other sentence and fi
    inf_distill_vexp: float = 0.0  # 14 Dec VIOLATED EXPECTATIONS: a closed-book row whose first answer byte the trunk predicted confidently (p > 0.5) and wr
    inf_distill_read_xinv: float = 0.0  # 14 Dec kra127 CROSS-WORDING INVERSE HEAD (INTACT): in an open-book row, from the trunk's states at the ends of the two n
    inf_distill_read_xinv_sadl: float = 0.0  # 15 Dec kra137: ANTI-COLLAPSE on the cross-wording head's codes before their L2 norm (- log excitation, after SADL), weig
    inf_distill_wake_pd_T: float = 2.0  # distillation temperature (the paper's best: 2)
    inf_distill_wake_pd_ce: float = 0.0  # + this x cross-entropy on the true answer bytes (0 = soft targets only)
    inf_distill_align: float = 0.0  # 12 Nov VIEW ALIGNMENT (after LLM-JEPA; toy: facts only READ answered 0.64 -> 0.88): > 0 = + this x (1 - cosine) between 
    inf_distill_align_detach: int = 1  # 1 = the declaration's state is a stop-gradient target (reading is left alone); 0 = both sides trained (the toy)
    inf_distill_align_src: int = 1  # 1 = the declaration is the fact's stored source sentence when its answer is found there; 0 = always 'A r ans.'
    inf_distill_align_lf: int = 0  # 12 Nov LABEL-FREE ALIGNMENT (toy B: never-asked facts 0.79 -> 0.92): 1 = half the never-asked control facts (second hash
    inf_distill_align_para: int = 0  # 12 Nov PARAPHRASE ALIGNMENT (toy: never-taught facts asked in a paraphrase 0.61 -> 0.82): 1 = taught facts also asked wi
    inf_distill_multiphrase: int = 0  # 2 Dec MULTI-PHRASING: > 1 = each fact's distillation wordings spread over up to this many phrasings of its relation (the
    inf_distill_false_probe: int = 1  # 12 Nov READOUT: FALSE MEMORY PROBE - questions about facts never read (fresh names; known subjects with a relation they 
    inf_distill_false_probe_n: int = 64  # questions per group (fresh names / missing relations / known facts; 32 before 12 Nov, 23:00); + the ABSTENTION readout
    inf_fm_gate: int = 0  # 3 Dec kra70 FAMILIARITY GATE (answer rule): answer (A, r) only if the fast store has read A and the name memory
    inf_fm_cost: int = 0  # 3 Dec kra71 READOUT: [DISTILLATION, GATE COST] - planted facts read but not recorded: right answers the gate would block
    inf_fm_fresh_unread: int = 0  # 3 Dec kra71: the false-memory probe skips made-up names the fast store has read (they are not never-read)
    inf_fm_evid_para: int = 0  # 4 Dec kra74: the evidence gate also accepts a read sentence 'A r2 ...' whose relation r2 the relational module merged wi
    inf_fm_answer_read: int = 0  # 4 Dec kra74 SYSTEM ANSWER readout: the read sentence's object where a read sentence exists, else the gated trunk answer
    inf_fm_consol: int = 0  # 5 Dec kra75: ledger of facts answered right from the read sentence, asked again at later visits (trunk / store / recorde
    inf_fm_consol_n: int = 64
    inf_distill_probe_recog: int = 0  # 10 Dec kra97 (readout): with inf_distill_probe_n > 32, k > 0 = RECOGNITION ANSWERING - the answer among k names read in 
    inf_distill_wake_rp: float = 0.0  # 10 Dec kra99 RETRIEVAL PRACTICE (MODEL CHANGE when > 0): question rows of taught facts the trunk recognises (first among
    inf_distill_probe_cands: int = 0  # 10 Dec kra99 (readout): recognition from candidates found WITHOUT labels (known names in stored sentences naming the sub
    inf_lmem: int = 0  # 11 Dec kra100 (readout, with inf_distill_probe_n > 32): LATENT MEMORY OVER THE MODEL'S OWN STORE (latmem.py) - stored se
    inf_lmem_n: int = 8000  # stored sentences in the latent memory (the probe facts' sources always in)
    inf_lmem_steps: int = 1500  # encoder training steps at each sleep
    inf_rhead: int = 0  # 11 Dec kra101 (readout, with inf_distill_probe_n > 32): k > 0 = RETRIEVAL HEAD - a head on the trunk's statement states 
    inf_rhead_train: int = 600  # taught facts the head trains on at each sleep
    inf_rhead_steps: int = 800  # head training steps
    inf_cverify: int = 0  # 11 Dec kra102 (readout, with inf_distill_probe_n > 32): k > 0 = COMPLETE, THEN VERIFY - the trunk's top inf_cverify_top 
    inf_cverify_top: int = 3  # trunk candidates verified per question
    inf_cverify_steps: int = 1500  # code training steps at each sleep
    inf_cverify_top2: int = 0  # 11 Dec kra103: > 0 = the readout also reported with this many trunk candidates verified (e.g. 10; one lookup pass)
    inf_cverify_n: int = 200  # 11 Dec kra103: taught probe facts asked (control facts 3/4 of this, fresh names half)
    inf_cverify_jepa: int = 0  # 11 Dec kra103: 1 = the same readout ALSO with the memory code trained as a proper JEPA (context encoder + predictor ->
    inf_cverify_jepa_sig: float = 0.05  # SIGReg weight on the context embeddings (LeJEPA's lambda)
    inf_cverify_jepa_ema: float = 0.996  # target encoder EMA momentum at the start (rises to 1 by the last step)
    inf_cverify_jepa_sigs: str = ''  # 11 Dec kra103b: a comma list of SIGReg weights, one JEPA arm each (e.g. '0.5,2,8'); '' = inf_cverify_jepa_sig only
    inf_cverify_jepa_regs: str = ''  # 11 Dec kra103c: anti-collapse term per JEPA arm instead of SIGReg - comma list of kind:weight, kinds vicreg (variance
    inf_cverify_jepa_loss: str = 'cos'  # 11 Dec kra103d: 'ln' = I-JEPA's loss (layer-normed target, smooth L1, prediction not normalised) with lookup centred
    inf_cverify_dump: str = ''  # 11 Dec kra103e: a path prefix - the readout's states, pairs and questions saved each visit (<prefix>_v<N>.pt)
    inf_cverify_dump_bytes: int = 0  # 12 Dec kra111: 1 = also save per-byte last-block states and surprisal of the store and the statements (hierarchy tests)
    inf_cverify_white: int = 0  # 11 Dec kra103f: 1 = both memory codes trained on the trunk's states WHITENED on the store's mean and covariance
    inf_cverify_trace: int = 0  # 12 Dec kra104b: 1 = COMPACT EVIDENCE TRACES readout (half the taught facts' sources evicted; byte / int8 latent traces)
    inf_cverify_open: int = 0  # 12 Dec kra104a: k > 0 = the check with the trunk's OWN candidates (top k first bytes, greedy) instead of a list
    inf_cverify_open_n: int = 150  # questions per group for the open-candidate readout
    inf_cverify_chain: int = 0  # 12 Dec kra105: n > 0 = TWO-STEP answers, each step verified (n chains with both premises stored, n/2 with one removed, f
    inf_ws_bs: int = 64  # 12 Dec kra106 SPEED: rows per forward pass in the state / candidate-scoring / generation helpers (512 on an 80 GB GPU; r
    inf_distill_no_superseded: int = 0  # 12 Dec kra119 MODEL CHANGE: a recorded fact superseded by a newer record (same subject and relation, reading order) is n
    inf_distill_mct: int = 0  # 12 Dec kra119 MODEL CHANGE: the newer fact taught with the trunk's own stale recall in front (memory-conditioned trainin
    inf_weights_readout: int = 0  # 12 Dec kra119: readout - FROM THE WEIGHTS (store and memory off): the composites the system wrote, and facts that moved 
    inf_rule_steps_write_verify: int = 0  # 12 Dec kra119 MODEL CHANGE: a new step write needs both premises supported by this sleep's memory code and not supersede
    inf_rule_steps_retract_contra: int = 0  # 12 Dec kra117 MODEL CHANGE: an earlier step-by-step write is retracted only when its re-derivation gives a DIFFERENT gat
    inf_cverify_mdl: int = 0  # 12 Dec kra117: readout - the store's DESCRIPTION LENGTH given the trunk and the memory check with redundant (predicted) 
    inf_cverify_qtrain: int = 0  # 12 Dec kra119: the memory code also trained to match the QUESTION ('A r ', no answer) to its source sentence (retrieval 
    inf_cverify_rag: int = 0  # 12 Dec kra118: readout - k stored sentences nearest each question; the trunk reads candidate answers from them in contex
    inf_lean2: int = 0  # 12 Dec kra115 SPEED (readouts only): 1 = one name-memory readout per state (the configured value mode; no gate variant),
    inf_cverify_extra_every: int = 1  # 12 Dec kra115: the evidence readouts (updates, traces, two steps, own candidates) every N visits; trunk picks every visi
    inf_cverify_vouch: int = 0  # 12 Dec kra107: 1 = THE TRUNK PICKS, MEMORY VOUCHES readout (the trunk's first answer, answered only where its statement 
    inf_cverify_update: int = 0  # 12 Dec kra109: n > 0 = FACTS THAT CHANGE readout (n taught facts get a newer rival sentence; trunk / support / recency r
    inf_distill_probe_rank: int = 0  # 9 Dec kra95 (readout): with inf_distill_probe_n > 32, also the answer's rank among 10 candidates ([CONSOLIDATION, RANK])
    inf_distill_probe_n: int = 32  # 9 Dec kra93 BIGGER CONSOLIDATION TEST (readout): taught / never-taught facts asked of the trunk alone after each visit
    inf_fm_consol_pool: int = 0  # 9 Dec kra93 BIGGER CONSOLIDATION TEST: per visit up to this many more planted facts read-not-recorded enter the ledger
    inf_fm_ledger_gate: int = 0  # 5 Dec kra78: the gate admits the TRUNK's answer for a taught ledger fact whose sentence the store has evicted
    inf_fm_ledger_conf: float = 0.0  # 6 Dec kra81: the ledger gate admits the trunk's answer only if its confidence (first answer byte) is at least this
    inf_kmc_rulej_e2: int = 0  # 6 Dec kra82: readout - latent search by energy over route J's operators (min over the K most likely bridges), energy abs
    inf_kmc_rulej_belief: int = 0  # 7 Dec kra88: readout - belief in the latent traces (direct energy = what was read, derived = the rule; on record / proba
    inf_belief_traces: int = 0  # 8 Dec kra89 (MODEL CHANGE when 1): route J / step / JEPA writes consolidated as BELIEF TRACES in the composite relation'
    inf_belief_tau: float = 0.3  # 8 Dec kra89: the energy a belief trace is pulled down to (read facts: about 0 under the 'cos' objective)
    inf_belief_neg: float = 0.6  # 8 Dec kra89: the energy a retracted write is pushed above
    inf_belief_notrunk: int = 0  # 8 Dec kra89 (MODEL CHANGE when 1): written composites are NOT taught to the trunk (all kept with the held-back control);
    inf_belief_answer: int = 0  # 8 Dec kra89: readout - the SYSTEM ANSWER PATH: on record only from the store's provenance index (the key was read), else
    inf_belief_gate: int = 0  # 12 Dec kra108: 1 = MEMORY GATE on the system answer path - a PROBABLY answer is kept only when both premises of its chai
    inf_belief_gate_nq: float = 0.95  # 12 Dec kra117: the null-chain quantile of the gate's cut (kra115 G4 v3 CUTS: 95% NEVER-READ .07 at -.12 right; 90% .10 a
    inf_belief_wrong_src: int = 0  # 12 Dec kra120: readout - WHERE THE WRONG BELIEFS COME FROM (wrong rule, superseded premise, premise never read, read pre
    inf_mix_bynames: int = 0  # 12 Dec kra120: MODEL CHANGE - the JEPA dream-pair selection takes its names from the byte reader (inf_units_mode bytes),
    inf_rt_eval: int = 0  # 12 Dec kra121: readout - REAL-TEXT EVALUATION of the system: Re-DocRED questions (stated / document-level / unread / fre
    inf_rt_eval_n: int = 150  # questions per group
    inf_rt_eval_k: int = 5  # stored sentences nearest each question that the trunk reads an answer from
    inf_rt_eval_mem: int = 0  # the newest N stored sentences as the memory (0 = the whole store; local checks: a cap for speed)
    inf_rtx_directed: int = 0  # 12 Dec kra121: the real-text recall readouts ask the DIRECTED gold relations (the embed's own list is unordered: some qu
    inf_rt_eval_nameidx: int = 0  # 12 Dec kra122: the real-text system path also reads answers from up to N stored sentences that hold the subject's bytes 
    inf_rt_eval_hops: int = 0  # 12 Dec kra122: RETRIEVAL-TIME RECURRENCE - with the name index, N sentences per bridge name; the trunk reads the answer 
    inf_rt_eval_read: int = 0  # 13 Dec kra123: READING IN OTHER FORMS readout - copy (sentence, then the same sentence cut before the answer) and recogn
    inf_cverify_cloze: int = 0  # 12 Dec kra122: the memory code also trained on N label-free CLOZE pairs - a stored real sentence's prefix up to a byte-n
    inf_belief_gate_rec: int = 0  # 12 Dec kra122: the memory gate keeps a PROBABLY chain only when both premises are in the reader's records (GPU kra121 / 
    inf_bytes_chainread: int = 0  # 12 Dec kra122: the byte reader reads a chain-form statement 'A r B > C' as 'A r C' (GPU kra121: chain-form composites re
    inf_belief_fly_q: float = 0.75  # 8 Dec kra89: on-the-fly cut = this quantile of the derived energies of the system's own unrecorded answers
    inf_belief_fly_prec: float = 0.0  # 8 Dec kra89b: when > 0 the on-the-fly cut is calibrated on the system's OWN RECORDS instead: the largest derived energy 
    inf_belief_rec_read: int = 0  # 8 Dec kra89b: the provenance index also covers composites READ in the text of visited domains when the reader did not re
    inf_belief_read_ex: int = 0  # 8 Dec kra89c: belief traces also refit composites the reader recorded none of, on the composites READ in the text of vis
    inf_belief_null_q: float = 0.0  # 8 Dec kra89d: when > 0 the stored-belief cut is capped at this quantile of the operator's best direct energy on subjects
    inf_belief_null_neg: int = 0  # 8 Dec kra89e: when 1 the belief traces also push the best direct energy of subjects held nothing for (no record, no beli
    inf_lc: int = 0  # 8 Dec kra90 (readout): LEARNED LATENT COMPOSITION vs ENFORCED RULES vs both on the trunk's codes of the distant records 
    inf_lc_belief: float = 0.0  # 9 Dec kra90b (readout, needs inf_lc): BELIEF GATE - answer only when the learned composition's margin clears a threshold
    inf_lc_few: int = 0  # 9 Dec kra90b (readout; also on whenever inf_lc_belief > 0): FEW-PAIR NAMING - relations named by 1/3/10/30 told pairs, o
    inf_lc_agree: int = 0  # 10 Dec kra96 (readout, with inf_lc_belief): AGREEMENT GATE - B LEARNED's answer only where the rule path (A ENFORCED) fi
    inf_lc_inst: float = 0.0  # 10 Dec kra98 (readout, with inf_lc): HOLD BOTH - the learned code also recognises its exact context from a damaged copy 
    inf_lc_mem: int = 0  # 10 Dec kra98 (readout, with inf_lc): LATENT MEMORY - the codes as keys of a memory of what was read: exact @1, read vs n
    inf_lc_hidden: int = 256  # kra90b: hidden size of the learned composition (compression test's small network: 16)
    inf_lc_dim: int = 32  # kra90b: code size of the learned composition (small network: 8)
    inf_lc_every: int = 2  # every N visits
    inf_lc_docs: int = 2000  # distant documents used (20% test, 34% of the rest told)
    inf_lc_steps: int = 3000  # composition training steps
    inf_lc_q: int = 1500  # queries at most
    inf_kmi_bytenames: int = 0  # 8 Dec kra90c (MODEL CHANGE when 1, with byte names): the key memory's subject and statement spans come from the byte-nam
    inf_kmc_rulej_e2_k: int = 8  # bridges searched
    inf_kmc_rulej_e2_write: int = 0  # 7 Dec kra84: MODEL CHANGE - ENERGY WRITES: where route J's greedy composite fails the margin gate, the latent search by 
    inf_kmc_rulej_e2_write_q: float = 0.05  # the never-read energy quantile used as the cut
    inf_mem_guard_gb: float = 0.0  # 6 Dec kra80: the memory guard's limit in GB, the same on every card (0 = inf_mem_guard's share of the device, as before)
    inf_fm_teach_read: int = 0  # 5 Dec kra76: facts answered right from a read sentence join the sleep's question pool (a fifth held back as control)
    inf_fm_evid: int = 0  # 4 Dec kra73 EVIDENCE GATE (answer rule, readout): the familiarity gate's second check also passes when the fast
    inf_copy_probe: int = 0  # 3 Dec kra70 READOUT: [IN-CONTEXT COPYING] - a random string written twice, a made-up fact stated then asked (trunk only)
    inf_copy_probe_n: int = 48
    inf_copy_warm: int = 0  # 15 Dec kra129: COPY WARM-UP (max steps) before the first visit - repeated random strings, loss on the second copy only, 
    inf_copy_warm_stop: float = 1.0  # bits a byte on the second copy (mean of the last 50 steps) that ends the warm-up early
    inf_copy_warm_lr: float = 0.001
    inf_copy_warm_bs: int = 16
    inf_copy_warm_lr_cap: float = 0.0  # 15 Dec kra128b: the warm-up lr is capped at this x the main lr (0 = no cap); GPU kra128 diverged at 0.003 (main lr 0.000
    inf_copy_warm_guard: float = 1.0  # 15 Dec kra128b DIVERGENCE GUARD: a rise of this many bits over the first 10 steps (median) restores the weights, lr / 4 
    inf_copy_keep_max: float = 12.0  # 15 Dec kra128b: a copy-keep batch whose loss is over this (bits a byte) or non-finite adds no gradient
    inf_copy_keep: float = 0.0  # 15 Dec kra131: COPY KEEP weight - copy rows ('abc | abc.', loss on the second copy) added to every k-th training step of
    inf_copy_keep_every: int = 4
    inf_copy_keep_bs: int = 8
    inf_copy_params: str = 'all'  # 15 Dec kra134: 'blocks' = copy rows (warm-up and keep) train the mixing blocks only, not embeddings, n-grams, heads
    inf_rt_rename: float = 0.0  # 15 Dec kra138 CONSISTENT RENAMING (MODEL CHANGE): share of training rows whose repeated byte-reader names get one fresh 
    inf_jepa_obj: float = 0.0  # 15 Dec kra139 ONE JEPA OBJECTIVE (MODEL CHANGE): LeJEPA (centre of views + SIGReg) on two wordings of one fact and quest
    inf_jepa_mv: int = 0  # 17 Dec MULTI-VIEW READER JEPA (with inf_jepa_obj > 0): one LeJEPA term per fact with 2 GLOBAL views (the source and the 
    inf_jepa_mv_center: int = 1  # 17 Dec: trunk states centred and standardised (batch mean / std over all views, detached) before the projector
    inf_jepa_mv_sig: float = 0.05  # 17 Dec: SIGReg weight (LeJEPA default), averaged over the views, 1024 directions
    inf_jd_rng_iso: int = 0  # 17 Dec kra129: the JEPA dream selector trained on a forked, seeded torch stream (run's own random stream untouched; 1 in
    inf_win_sched: str = ''  # 15 Dec kra140 STARTING SMALL (MODEL CHANGE): first-visit training windows cut to these lengths in turn, e.g. '64,128' (t
    inf_copy_protect: float = 0.0  # 15 Dec kra141 CLOSE THE SENSITIVE PERIOD (MODEL CHANGE): EWC-style pull of the copy circuit's weights to their post-warm
    inf_lean_every: int = 0  # 15 Dec LEAN READOUT SCHEDULE: the readout-only options in inf_lean_keys run every N-th visit and the last one (0 = every
    inf_lean_keys: str = 'inf_cverify,inf_rt_eval,inf_index_readout,inf_compress_gain,inf_rt_swap_n,inf_bench_swap'
    inf_copy_mix: float = 0.5  # 15 Dec kra136: with inf_copy_src 'mix', the share of copy rows that are random letters (the rest real text)
    inf_copy_src: str = 'random'  # 15 Dec kra133 (16 Dec kra145 'slots': real text, names replaced by fresh names; byte loss on the names only): 'mix' (kra
    inf_copy_jepa: float = 0.0  # 16 Dec kra145: with inf_copy_src 'slots', weight of the FRAME JEPA (LeJEPA views: mean trunk state over the first copy's
    inf_copy_var: float = 0.0  # 16 Dec kra145: with 'slots', share of VARIATION rows (the second copy has other fresh names in the same frame: no byte l
    inf_copy_frame_w: float = 0.0  # 16 Dec kra145: with 'slots', weight of the byte loss on the frame (non-name) bytes of the second copy (0 = names only)
    inf_copy_jepa_sig: float = 0.05  # 16 Dec kra145b: SIGReg weight of the frame JEPA (0.05 collapsed to effective rank 1.2 of 64 with ~8 view pairs a batch)
    inf_copy_jepa_pred: int = 0  # 16 Dec kra146: frame JEPA with a PREDICTOR (first copy's code -> second copy's code, MSE, gradients through both sides a
    inf_copy_jepa_queue: int = 0  # 16 Dec kra146: SIGReg over the current codes plus a queue of this many past codes (detached), so the Gaussian test sees 
    inf_distill_gate_pool: int = 0  # kra24: the gate's keep-gq threshold calibrated on the last N sleeps' right answers together (0 = one sleep)
    inf_distill_gate_leak: float = 0.0  # kra22: if > 0 the GATED ANSWERS threshold is calibrated so at most this share of never-read questions get a stored name
    inf_distill_gate_q2: float = 0.0  # kra22: a SECOND calibrated gate printed beside the first (0 = off); kra22 sets q 0.9 and q2 0.75 for continuity
    inf_distill_gate_q: float = 0.75  # GATED ANSWERS readout: the trunk answers only above the confidence threshold that kept this share of its right answers
    inf_compress_gain: int = 2  # 12 Nov READOUT: COMPRESSION GAIN (inference.compress) every N visits (default 2 from 12 Nov, 23:00; 0 = off): does the t
    inf_compress_n: int = 600  # joins sampled (pairs: up to 10x as many)
    inf_extract_gain: int = 0  # 13 Nov READOUT: EXTRACTION GAIN inside the compression-gain readout (inference.compress): does a candidate record (two n
    inf_extract_n: int = 1500  # candidate records sampled
    inf_sstore: int = 0  # 13 Nov SURPRISE-GATED STORE (MODEL CHANGE when on): real-text sentences enter the fast store only if the trunk finds
    inf_sstore_q: float = 0.5  # share of scored sentences admitted
    inf_sstore_n: int = 64  # sentences scored per store call at most (the rest admitted at rate inf_sstore_q at random)
    inf_sstore_warm: int = 50  # sentences per visit admitted ungated while the visit's running quantile warms up
    inf_sstore_win: int = 100  # the running quantile is over the visit's last N scored sentences (the trunk's surprise falls as it learns)
    inf_premises: int = 0  # 13 Nov READOUT: PREMISES AT SCALE (inference.premises) every inf_premises_every visits: a SEPARATE record store reads
    inf_premises_path: str = ''  # train_distant.json(.gz) (the notebook downloads it); empty = benchmark documents only
    inf_premises_every: int = 2  # visits between readouts
    inf_premises_visits: int = 10  # the distant set is spread over this many visits
    inf_premises_k: str = '4,16'  # name classes of the block models fitted (wording classes inf_premises_m)
    inf_premises_m: int = 128
    inf_premises_score_max: int = 400000  # new distant records scored by the trunk per readout at most (sampled)
    inf_premises_ac_max: int = 600000  # A-C inference over a fixed sample of at most this many scored records (time)
    inf_premises_typed: int = 0  # 13 Nov READOUT (with inf_premises): TYPED INFERENCE - universal schema relations, a relational-wording scorer, typed cou
    inf_premises_typed_n: int = 80000  # distant records sampled as premises for typed inference (time)
    inf_premises_typed_train: int = 200000  # records the relational-wording learner trains on
    inf_rti_write: int = 0  # 13 Nov END-TO-END REAL-TEXT INFERENCE (MODEL CHANGE when on; needs inf_premises): premises chosen label-free from the
    inf_rti_keep: float = 0.1  # share of scored records kept as premises (by trunk surprise + block association)
    inf_rti_n: int = 600  # new 2+ bridge proposals checked per readout (most bridges first)
    inf_rti_rank: int = 10  # the check: C ranked in the trunk's top N of C and 9 names of its class; 10 = readout only (13 Nov: the trunk's check is 
    inf_rti_max: int = 200  # inferences written per readout at most
    inf_rti_bridges: int = 2  # distinct bridge names an A-C proposal needs
    inf_rti_policy: str = 'surprise'  # premise choice: surprise (trunk), both (surprise + block association), random
    inf_rti_rows: int = 0  # 14 Nov RTI DOSE (MODEL CHANGE when > 0; cg27a_rcode2): this many rows of taught real-text inferences added to every ques
    inf_rti_conf_retype: int = 0  # kra23: a confirmed inference takes its confirming record's own clean wording and order (fewer conflicting answers under 
    inf_rti_conf_docs: int = 0  # kra22: a tentative inference is confirmed only with relational records in this many distinct documents since its write (
    inf_rti_nameshape: int = 0  # kra22: code writes skip pairs whose names contain digits, brackets or quotes (numbers, years, fragments)
    inf_rti_judge: int = 0  # readout (kra23): SELF-SUPPORT JUDGE - own vs swapped subject log-prob margin, AUC right vs wrong
    inf_rti_audit: int = 0  # readout (kra23): print 40 newly confirmed inferences with labels for a hand audit
    inf_rti_src: int = 0  # readout (kra22): TRANSFER SOURCE - the prior control split by what a held-back inference shares with the trained ones
    inf_rti_rank_recall: int = 0  # readout: written inferences' answer ranked among 10 written answers (open-ended exact recall cannot see real names)
    inf_rti_rows_ref: int = 0  # > 0: weight the dose loss by rows / inf_rti_rows_ref, so each row pushes as hard as at that many rows (the loss is a mea
    inf_rti_nodecay: int = 0  # 20 Nov kra15: 1 = the real-text inferences' dose rows are exempt from the question rows' visit decay (inf_distill_wake_d
    inf_rti_chain: int = 0  # 20 Nov kra16 CHAIN FORM (MODEL CHANGE when 1): code-written inferences keep their premises as text; the dose rows are al
    inf_rti_code: int = 0  # 14 Nov INFERENCE BY COMPRESSING THE FACT TABLE (MODEL CHANGE when on; cg27a_rcode): write the held-out pairs whose low-r
    inf_rcode_k: int = 128  # code dimensions (truncated SVD of the PPMI name x name record graph)
    inf_rcode_sel: str = 'code'  # which pairs to write: 'code' (most similar codes), 'code+aa' (rank sum of the code and Adamic-Adar; cg27a_rcode3) or 'co
    inf_rcode_selreport: int = 0  # readout: labelled share of the top 100 / 200 / 400 under each selection rule
    inf_rcode_asym: float = 0.0  # 14 Nov ASYMMETRY FILTER (MODEL CHANGE when > 0; cg27a_rasym): write only pairs with |log degree ratio| above this (one n
    inf_kmem: int = 0  # 15 Nov KEYED MEMORY (readout; inference.kmem): a sparse key-to-key memory addressed by the subject's name code and a JEP
    inf_kmem_n: int = 128  # product keys n x n slots
    inf_kmem_rows: int = 20  # write rows per fact
    inf_kmem_replay: float = 0.25  # persistent memory: share of each write batch re-writing earlier facts
    inf_kmem_lr: float = 0.05  # memory values learning rate (Adam)
    inf_kmi: int = 0  # 15 Nov INTEGRATED KEYED MEMORY (MODEL CHANGE when on; cg27a_kmi): the question rows read a keyed memory (subject name x 
    inf_kmi_n: int = 128  # product keys n x n slots
    inf_kmi_lr: float = 0.02  # memory values learning rate (Adam; values are logit vectors)
    inf_kmi_gate: int = 0  # 15 Nov GATE (MODEL CHANGE when on; cg27a_kmg): the memory answers only where its address was written (the subject was
    inf_kmi_counter: int = 0  # readout: counter-write retraction of the WRONG inferences on a copy of the memory (oracle)
    inf_kmc: int = 0  # 15 Nov CONSOLIDATION THROUGH THE MEMORY (MODEL CHANGE when on; cg27a_kmc): written inferences teach the keyed memory at 
    inf_kmc_mode: str = 'margin'  # retraction: 'margin' (counter-write, cg27a_kmc) | 'byte' / 'wide' (only the retracted answer's bytes lowered in the slot
    inf_kmc_passes: int = 8  # byte edit: passes over the retracted rows until every answer byte is below -margin
    inf_kmc_steps: int = 60  # counter-write steps (32 retracted rows + 32 kept rows each)
    inf_kmc_margin: float = 1.0  # counter-write: the memory's support for a retracted answer pushed below -margin (nats per answer byte)
    inf_rret_sig: str = 'short+pmi'  # the judge's signal ('rel+cc', 16 Nov: rank of the relational count + rank of the containment-aware typed confirmation; o
    inf_kmi_namekey: str = 'trunk'  # the subject half of the address: 'trunk' (the trunk's name code, recomputed each readout) or 'hash' (byte 3-gram
    inf_kma: int = 0  # 15 Nov ALL-TEXT ADDRESS (MODEL CHANGE when on; cg27a_kma): the memory's address computed at EVERY byte of any text from 
    inf_kmfb: int = 0  # 15 Nov READOUT: MEMORY FEEDBACK FROM READING (inference.kmem): real text read since the first writes grades each memory 
    inf_kmfb_n: int = 4000  # spans per readout
    inf_rti_retype: int = 0  # 16 Nov RETYPE ON CONFIRMATION: a kept inference that a later relational record states is rewritten in that record's word
    inf_rti_adapt: int = 0  # 16 Nov ADAPTIVE BUDGET: the next write's size from the last judged batch (blocks of 100 by rank; stop at a block with
    inf_rti_adapt_stop: float = 0.1  # fewer than this share confirmed; one block past the last passing one)
    inf_rti_adapt_max: int = 400  # largest write
    inf_rti_clean: int = 0  # 16 Nov TYPED WORDING CLEANUP: 1 = the class-pair table ignores wordings that start or end with punctuation (') was')
    inf_rti_comp: int = 0  # 16 Nov TYPED COMPOSITION: a table premise wordings (A-B, B-C) -> conclusion wording, learned from kept inferences a late
    inf_rret_list2: int = 0  # 16 Nov WIDER LIST FILTER for the judge and typing: one comma + 'and' / 'or' ('X , Y and Z') is a list too (offline +0.02
    inf_kmc_useful: int = 0  # 16 Nov THE USEFULNESS KEEP RULE: an inference reaches the trunk only if judged and kept AND useful - the keyed memory sa
    inf_kmc_useful_thr: float = 0.0  # mean bits saved per span above which it is useful
    inf_kmc_useful_span: int = 0  # 1: usefulness over the whole span after the subject (wording + name; offline: more kept, memory 0.80-0.83 right),
    inf_kmc_useful_open: int = 0  # 16 Nov: 1 = usefulness (and the memory-feedback readout) read with the inference slots OPEN even under the gate rule
    inf_kmc_useful_cum: int = 0  # 16 Nov: 1 = the keep rule reads usefulness summed over every visit since the write (offline steadier: 0.81 / 0.78 vs 0.7
    inf_kmc_keyread: int = 0  # 16 Nov KEY-RETURNING MEMORY readout (route C): pointer table of answer names per slot; two-hop by key vs decoding
    inf_kmc_keyread_k: int = 5  # names carried from hop 1 to hop 2
    inf_kmc_compose: int = 0  # 17 Nov THE COMPOSING BUILD: the key-returning memory writes two-hop conclusions 'A r2 C' to the inference ledger
    inf_kmc_compose_n: int = 100  # written per sleep (judged, kept and taught like any inference)
    inf_kmc_compose_src: int = 3000  # memory entries used as first hops
    inf_kmc_compose_rule: str = 'any'  # 17 Nov: which chains compose: 'any' (A r2 C, kcp), 'rules' (relational-module rules r1 o r2 -> r3), 'same' (r o r -> r),
    inf_kmc_probe2: int = 0  # 17 Nov READOUT (prediction-time): the two-hop probe questions answered through the key-returning memory's two reads
    inf_kmc_rulecomp: int = 0  # 18 Nov READOUT, route A (prediction-time): composite-relation questions answered by two memory reads via the relational 
    inf_kmc_rulecomp_k: int = 5  # route A: names carried from read 1 to read 2 (local kra3 visit 2: top 1 0.80 vs top 5 0.66)
    inf_kmc_rulecomp_write: int = 0  # 18 Nov MODEL CHANGE: route A's composites (two memory reads, pool pointer table) are what the relational module writes
    inf_kmc_rulecomp_wthr: float = 0.5  # route A writes: minimum composite score
    inf_kmc_rulecomp_oracle_write: int = 0  # local only: allow route A writes with the ORACLE rule when none is learned (labelled)
    inf_kmc_rulecomp_norm: int = 0  # route A writes decode through the slot-normalised pool table (crowded slots count less)
    inf_kmc_rulecomp_wgate: int = 0  # route A writes only where the subject and the first read's top name are written subjects of the memory and that read is 
    inf_kmc_rulecomp_reverify: int = 0  # route A writes re-verified every sleep with the gated two reads; those that fail are retracted (no longer taught)
    inf_kmc_rulecomp_gA: int = 1  # write gate parts: the subject is a written subject of the memory
    inf_kmc_rulecomp_gB: int = 1  # ... the first read's top name is a written subject
    inf_kmc_rulecomp_gd1: float = 0.5  # ... the first read's top name has at least this weight
    inf_kmc_rulecomp_decode: int = 0  # N > 0: ROUTE D readout on N composites - the trunk decodes B, then C, via the learned rule (store and memory off)
    inf_kmc_rulecomp_dwrite: int = 0  # 18 Nov MODEL CHANGE (kra4): route D's two-step decoded composites are the relational module's writes (needs inf_kmc_rule
    inf_kmc_rulecomp_dwrite_n: int = 150  # route D writes: subjects asked per sleep
    inf_kmc_rulecomp_dgate: int = 0  # route D writes: abstain unless the decoded B has a RECORDED fact for the second relation (blocks a top-level name with n
    inf_kmc_rulej: int = 0  # 18 Nov ROUTE J readout: operators per relation on the trunk's name codes fitted on recorded facts, composed latently via
    inf_kmc_rulej_lam: float = 0.1  # route J: ridge
    inf_kmc_rulej_thr: float = 0.05  # route J: margin gate (nearest minus second-nearest name similarity)
    inf_kmc_rulej_write: int = 0  # 18 Nov MODEL CHANGE: route J's gated composites are the relational module's writes
    inf_kmc_rulej_write_agree: int = 0  # 26 Dec kra183 MODEL CHANGE: a route J write needs this many seeds of route J (the run's + more) to give the SAME composi
    inf_kmc_rulej_write_two: int = 0  # 26 Dec kra183 MODEL CHANGE: a route J write only after it passed every gate in two consecutive sleeps (first pass: pendi
    inf_kmc_rulej_mlp: int = 0  # 19 Nov route J: hidden size of a per-relation MLP predictor (InfoNCE over recorded names); 0 = the linear operator
    inf_kmc_rulej_mlp_steps: int = 1500  # route J MLP: training steps per relation
    inf_kmc_rulej_snap: int = 0  # route J: snap the bridge B to the nearest recorded name before the second hop
    inf_distill_chainform: int = 0  # 19 Nov MODEL CHANGE: written composites taught and recalled in chain form 'A <relation> B > C.' (the bridge kept)
    inf_premises_subst: int = 0  # 19 Nov readout: substitution reader on the benchmark records (N swaps of A per record; 0 off)
    inf_distill_chain_conf: int = 0  # 19 Nov readout: made-up chains for novel subjects after chain-form teaching, and the trunk's confidence
    inf_rule_world_move: float = 0.0  # 19 Nov kra9: share of held-back rule-world leaves that MOVE (a new 'X is a child of M2' planted in another domain)
    inf_kmc_rulej_recent: int = 0  # 19 Nov kra9: route J fits each (subject, relation) on its MOST RECENTLY read answer only (belief revision by recency)
    inf_kmc_rulej_reverify: int = 0  # 19 Nov kra9 MODEL CHANGE: every earlier route J write re-derived each sleep; kept, REWRITTEN (new answer and bridge) or 
    inf_premises_wording: int = 0  # 19 Nov kra9 readout: self-trained wording reader (usefulness pseudo-labels) on the benchmark records
    inf_premises_states: int = 0  # 19 Nov kra9 readout: the same reader on the trunk's own states (N pseudo-labelled records a class; 0 off)
    inf_nm_update_first: int = 0  # 19 Nov kra11 FIX: the store's current object per (subject, relation) = the one introduced most recently (first sighting)
    inf_kmc_rulej_allrec: int = 0  # 19 Nov kra11: the composition routes (route J) read every recorded fact, the held-back control fifth too
    inf_kmc_rulej_obj: str = 'nce'  # 23 Nov kra44: route J predictor objective - 'nce' (InfoNCE over the recorded names) or 'cos' (NON-CONTRASTIVE: 1 - cosin
    inf_kmc_rulej_cmpobj: int = 0  # 23 Nov kra44 READOUT: route J refitted with the other objective (nce <-> cos) on the same targets
    inf_kmc_rulej_ens: int = 0  # 23 Nov kra44 READOUT: route J refitted with this many seeds; ENSEMBLE CONTRADICTION (false vs unknown claims)
    inf_kmc_rulej_ens_bag: int = 0  # 23 Nov kra45: the ensemble's seeds each fitted on a BOOTSTRAP resample of the recorded facts
    inf_rchain_selfwrite: int = 0  # 24 Nov kra48 MODEL CHANGE: gated step-by-step answers on up to N untaught real-text chains written and taught as chains,
    inf_rchain_selfwrite_verify: int = 0  # 24 Nov kra49: a self-written real-text chain only if both its links are recorded (the REM gate)
    inf_rchain_testfix: int = 0  # 23 Nov kra45: the real-text TEST chain set frozen once it is full
    inf_rchain_gates: int = 0  # 29 Dec kra199 READOUT: step-by-step answer gates compared (confidence, both links on record, either, both, learned on ta
    inf_rchain_beam: int = 0  # 29 Dec kra199 READOUT: K > 1 = the marginal over up to K bridges (the trunk's own + the record store's containers of A)
    inf_rchain_selfwrite_gate: str = ''  # 29 Dec kra200: the gate for self-written chains (beliefs): '' confidence (+ records under _verify) | record | confirmed 
    inf_cons_gate: int = 0  # 29 Dec kra200 MODEL CHANGE: 1 = the trunk's conclusion replay takes only conclusions whose premises each have >= inf_con
    inf_cons_gate_k: int = 2  # kra200: independent statements needed per premise
    inf_cons_gate_rule: str = 'count'  # 30 Dec kra202: 'uncontested' = a premise stated once also passes when no competing object of a single-valued relation is
    inf_grad_harm: int = 0  # 29 Dec kra200 MODEL CHANGE: an old domain's FiLM code and private n-grams are reset to zero when switching them off lowe
    inf_grad_harm_m: float = 0.01  # kra200: bits per byte the reset must save
    inf_grad_harm_n: int = 8  # kra200: batches measured per domain
    inf_distill_read_varset_contrast: float = 0.0  # 29 Dec kra200 MODEL CHANGE: on variation-set rows the asked subject's answer must beat the other fresh name at their fir
    inf_rule_steps: int = 0  # 23 Nov kra45 READOUT: STEP BY STEP on the rule world (learned rule plans, trunk answers each hop, gate)
    inf_kmc_rulej_ens_gate: int = 0  # 23 Nov kra46 READOUT: CONTRADICTED = margin gate passes AND seeds agree on another answer; UNKNOWN = gate fails
    inf_rule_steps_gtype: int = 0  # 23 Nov kra47: the step-by-step gate calibrated per question type
    inf_rule_steps_oracle: int = 0  # 23 Nov: LOCAL CHECKS ONLY - the oracle rule when none is learned, so the step-by-step code paths run
    inf_rule_steps_gforce: int = 0  # 23 Nov: LOCAL CHECKS ONLY - the step-by-step gate open
    inf_rule_steps_selfcal: int = 0  # 24 Nov kra49: the step gate rises above the confidence of every step write retracted on contradiction
    inf_jmem: int = 0  # 24 Nov kra50: the keyed-memory JEPA as a PARALLEL memory (readout only; platypus/inference/jmem.py)
    inf_jmem_steps: int = 1500  # its training steps per sleep
    inf_jmem_dim: int = 192
    inf_jmem_layers: int = 3
    inf_jmem_lr: float = 0.001
    inf_kmc_rulej_zema: float = 0.0  # 24 Nov kra51: route J's name codes smoothed with their codes from earlier sleeps (weight of the old code)
    inf_kmc_rulej_reverify_hyst: int = 0  # 24 Nov kra51: a route J write retracted / rewritten only after failing re-derivation at two successive sleeps
    inf_jmem_dream: int = 0  # 24 Nov kra52: the JEPA memory replays earlier domains' premises from its own recall (dream replay)
    inf_jmem_dream_min: float = 0.9  # 24 Nov kra52: dream replay only once the memory's one-hop recall on what it read is at least this (else the read text)
    inf_jmem_dream_gate: int = 0  # 24 Nov kra53: dream only the recalls above the memory's own one-hop gate (25% quantile of its right recalls' margins), n
    inf_jmem_answer: int = 0  # 24 Nov kra53: CROSS-CHECK readout - its gated two-hop answers on held-back composites vs route J; COMBINED route J / ste
    inf_jmem_write: int = 0  # 24 Nov kra53 MODEL CHANGE: its gated answers WRITTEN where route J and step by step abstain; re-derived each sleep; retr
    inf_jmem_wprec: float = 0.9  # 24 Nov kra53: its write / answer gate = the lowest margin at which its planted-composite answers are >= this precise (10
    inf_jmem_dprec: float = 0.95  # 24 Nov kra53: its dream gate = the lowest margin at which its recalls of read premises are >= this precise (20+); else t
    inf_jmem_write_agree: int = 0  # 24 Nov kra54: a JEPA write only where the trunk's (ungated) step-by-step answer is the same (kra53 GPU visit 4: JEPA wri
    inf_jmem_write_hyst: int = 0  # 24 Nov kra54: a JEPA write dropped on re-derivation only after failing at two successive sleeps
    inf_jmem_heldmax: int = 400  # 24 Nov kra54: held-back composites the JEPA memory answers each sleep (cross-check, writes, route J protection)
    inf_kmc_rulej_jprotect: int = 0  # 24 Nov kra54 MODEL CHANGE: a route J write that fails re-derivation is KEPT while the JEPA memory still answers the same
    inf_rule_steps_write_hyst: int = 0  # 24 Nov kra54: a step-by-step write dropped on re-derivation only after failing at two successive sleeps (kra52 v10: all 
    inf_jmem_moves: int = 0  # 25 Nov kra56 MODEL CHANGE: the JEPA memory trains on an EDITED premise (moved leaf) once read, in place of the old one (
    inf_jmem_edit_override: int = 0  # 25 Nov kra57 MODEL CHANGE: where the JEPA memory replaced a subject's first-hop premise (an edit read), its gated two-ho
    inf_jmem_edit_retract: int = 0  # 25 Nov kra58 MODEL CHANGE (with inf_jmem_edit_override): every written composite of a subject whose first-hop premise th
    inf_jmem_write_grounded: int = 0  # 25 Nov kra59 MODEL CHANGE: a JEPA memory two-hop answer whose two hops match premises the memory READ is written at its 
    inf_jmem_edit_nogate: int = 0  # 25 Nov kra60 MODEL CHANGE (with inf_jmem_edit_override): an edit override answer whose two hops match premises the memor
    inf_jmem_gate_rj: int = 0  # 25 Nov kra60 MODEL CHANGE: the JEPA memory's write / answer gate also calibrated (precision inf_jmem_wprec) on held-back
    inf_kmc_rulej_hop1_rec: int = 0  # 25 Nov kra61 MODEL CHANGE: route J's first hop is the reader's recorded (most recent) answer where one exists, the secon
    inf_jmem_src: str = 'planted'  # 27 Nov kra62d: what the JEPA memory learns the rule world from: 'planted' (the harness's planted premises, as before), '
    inf_jmem_src_debug: int = 0  # 28 Nov: print a few of the reader-sourced items and the memory's answers on them (readout only)
    inf_jmem_min_items: int = 0  # 28 Nov kra62d: the JEPA memory is not trained in a sleep with fewer premise sentences than this (0 = always trained)
    inf_jmem_min_rule: int = 0  # 28 Nov kra62e: nor with fewer RULE-WORLD premises than this (0 = no condition)
    inf_jmem_recency: int = 0  # 28 Nov kra62e: with the reader's records, extra replay copies for premises read in later-visited domains (weight 1 + thi
    inf_jmem_dream_seen: int = 0  # 28 Nov kra62f: with the reader's records, dream only premises the memory has already trained on (a new record - an edit'
    inf_jmem_edit_detect: int = 0  # 28 Nov kra62f: edits detected from the reader's records (two answers for one subject and relation; the newest current) f
    inf_jmem_delta: int = 0  # 28 Nov kra62g: a delta-rule edit memory (readout only) written once in reading order with the store's rule-world records
    inf_jmem_edit_delta: int = 0  # 28 Nov kra62h: for EDITED subjects the edit override takes its two hops from the delta-rule memory (needs inf_jmem_delta
    inf_jmem_edit_evid: int = 0  # 28 Nov kra62l READOUT: for moved facts, are the new and old sentences STORED (any wording) and RECORDED in the evidence 
    inf_units_sticky: int = 0  # 29 Nov kra62l MODEL CHANGE: a word once recorded as a fact's argument stays an entity (past the rarity limit inf_df)
    inf_bytes_refresh: int = 1500  # 1 Dec kra66-B (inf_units_mode='bytes', inference.bytenames): BYTE NAMES - the lexicon is relearned at a sleep once this 
    inf_bytes_common: int = 300  # 1 Dec kra66-B: units found in the most sentences that never form a name
    inf_bytes_iters: int = 6  # 1 Dec kra66-B: hard-EM iterations of the lexicon
    inf_bytes_sep: float = 0.75  # 1 Dec kra66-B: a byte is a learned separator when it is >= 0.4% of bytes and sits at a unit edge this often
    inf_bytes_sep_keep: float = 0.6  # 1 Dec kra66-B: a separator learned before stays one while its edge rate is at least this (hysteresis)
    inf_bytes_sep_mdl: int = 0  # 5 Dec kra76: separators chosen by description length (any content) instead of edge rates
    inf_bytes_sep_mdl_n: int = 6000
    inf_bytes_sep_guard: int = 0  # 17 Dec kra147: refuse a learned separator (but the commonest) whose stripped tokens are not read on their own ('Anbelzo'
    inf_bytes_burst: int = 0  # 5 Dec kra78: a rare token is a name only if BURSTY (Katz, over episodes of the sentences read) at least this (1.5)
    inf_bytes_burst_readout: int = 0  # 5 Dec kra78: 1 = burstiness measured and the refusals counted, but NOT applied
    inf_bytes_burst_ep: int = 40  # 5 Dec kra78: sentences an episode
    inf_bytes_first: int = 1000  # 1 Dec kra66-B: the first lexicon is learned during the first reading once this many sentences are held
    inf_edit_consol: int = 0  # 29 Nov kra65: READOUT - the trunk alone on true edits' composites, by whether the override's new conclusion is taught, h
    inf_jmem_edit_delta_gate: float = 0.0  # 29 Nov kra62n: the edit override's delta-memory hops only where both hops' margin is above this quantile of all one-hop 
    inf_jmem_warm: int = 0  # 24 Nov kra51: the JEPA memory's learning-rate warm-up steps
    inf_rule_world_movek: int = 0  # 24 Nov kra52: a moved leaf's new premise planted as often as an ordinary premise (else once)  (2 = kra53: in every premi
    inf_rule_steps_write: int = 0  # 23 Nov kra47 MODEL CHANGE: gated step-by-step answers written where route J abstained, re-derived each sleep
    inf_kmc_rulej_retract_contra: int = 0  # 23 Nov kra47 MODEL CHANGE: step-by-step writes retracted when route J (gate + seeds) contradicts them
    inf_kmc_rulej_stepwins: int = 0  # 7 Dec kra88 (MODEL CHANGE when 1): a route J write is retracted where the trunk's GATED step by step answers otherwise
    inf_kmc_rulej_retract_both: int = 0  # 7 Dec kra86 (MODEL CHANGE when 1): a step write is retracted on route J's contradiction only if the step-by-step route n
    inf_kmc_rulej_search: int = 0  # 23 Nov kra44 READOUT: LATENT PROGRAM SEARCH over route J's operators from each composite's recorded examples
    inf_kmc_rulej_adopt: int = 0  # 2 Dec kra69: 1 = rules found by route J's latent program search (composite relations of the rule world) are ADOPTED as r
    inf_kmc_rulej_adopt_min: float = 0.8  # 2 Dec kra69: the adopted program must be right on at least this share of the composite's recorded examples (local checks
    inf_rti_tentative: int = 0  # 19 Nov kra12 MODEL CHANGE: real-text inferences written TENTATIVE; taught and in the memory only once a later relational
    inf_rti_fadefix: int = 1  # 9 Dec kra93 FIX: a pair confirmed this pass is no longer also counted tentative or faded (the fade 'elif' bound to the r
    inf_rti_fade: int = 4  # 19 Nov kra12: visits after which an unconfirmed tentative inference fades (removed; never taught against)
    inf_rti_conf_min: int = 1  # 19 Nov kra12: relational records of the pair since the write needed to confirm
    inf_rti_conf_rated: int = 0  # 20 Nov kra17 (MODEL CHANGE when 1): only a record the seeded reader puts in its top half confirms a tentative inference
    inf_rti_reader: int = 0  # 7 Dec kra86 BUG FIX (MODEL CHANGE when 1): train the seeded reader whenever rated confirmation or the reader graph needs
    inf_rti_hedge: int = 0  # 7 Dec kra87 (MODEL CHANGE when 1): real-text inferences taught AS INFERENCES ('A probably r C'), never as read facts; re
    inf_rti_hedge_ul: int = 0  # 7 Dec kra87 (MODEL CHANGE when 1): + unlikelihood rows for each taught hedged inference under the plain wording
    inf_rti_conf_q: float = 0.5  # 21 Nov kra21: the reader-score quantile a confirming record must reach (0.5 = top half, kra17; 0.75 = top quarter: offli
    inf_rti_reconf: int = 0  # 21 Nov kra21 RE-CONFIRMATION (MODEL CHANGE when > 0): a confirmed inference with no relational record of its pair in the
    inf_premises_wide: int = 0  # 19 Nov kra13: wider distant records - same sentence 13-30 words apart, next sentence, pronoun-led sentences (length fiel
    inf_rcode_reader: float = 0.0  # 19 Nov kra13 MODEL CHANGE: the compressed fact table's graph from the wording reader's top share of records (0 = all rec
    inf_premises_knowledge: int = 0  # 19 Nov kra13: the wording reader also taught by every record of a confirmed real-text inference
    inf_premises_reverb: int = 0  # 19 Nov kra13: ReVerb relation phrases (used with N+ distinct pairs) as extra reader positives (0 off; needs spaCy)
    inf_premises_mi: int = 0  # 19 Nov kra13: multi-instance rounds for the wording reader (a positive pair keeps its best-scored mention)
    inf_premises_seed: int = 0  # 20 Nov kra14: SEEDED READER - n labelled records (own-document labels) of documents read replace the label-free teacher
    inf_premises_seed_ctx: int = 0  # 20 Nov kra14: the seeded reader also sees 3 words of context each side of the pair
    inf_premises_e2e: int = 0  # 19 Nov kra11 readout: END-TO-END real text - the reader's kept slice (wording, usefulness, parser) composed A-C through 
    inf_premises_parse: int = 0  # 19 Nov kra10 readout: the same reader on spaCy dependency paths (N pseudo-labelled records a class; 0 off; needs en_core
    inf_kmc_rulecomp_decode_e: int = 30  # route E readout (with route D): composites decoded with the integrated memory's learned values
    inf_kmc_rulecomp_clarify: int = 0  # readout: what route A uses (shuffled-table and plain-dictionary controls)
    inf_rti_typed: int = 0  # 16 Nov TYPED WRITES: a written inference is 'head <wording> tail' (the store's commonest relational wording for its clas
    inf_ku: int = 0  # 16 Nov KEYED CONTINUATION UNITS (inference.kunits): NAME, DATE, NUMBER keys with continuation memories from the text
    inf_ku_fill: int = 8000000  # bytes of each visited domain's training text stored per visit
    inf_ku_cap: int = 32  # continuations kept per key (the most recent)
    inf_ku_lr: float = 0.05  # the gate's online learning rate
    inf_ku_word: int = 0  # 16 Nov GENERIC WORD UNITS (readout): every word end keyed by its last 1-2 words; [GENERIC KEYED UNITS] vs the hand units
    inf_ku_word_fill: int = 2000000  # bytes of each visited domain's text stored for the word units
    inf_ku_word_cap: int = 16  # continuations kept per word key
    inf_kma_nori: int = 0  # 16 Nov THE GATE RULE: on ordinary text the all-text memory stays shut where the read weight lies mostly (0.5+) on the
    inf_smf: int = 0  # 16 Nov SPARSE MEMORY CONSOLIDATION IN THE TRUNK (inference.smf): a product-key memory layer beside the middle block's ML
    inf_smf_n: int = 256  # n x n value slots
    inf_smf_blk: int = -1  # the block it sits beside (-1 = the middle block)
    inf_smf_clip: float = 0.0  # > 0: written rows capped at this x the 99th percentile norm of the text-trained rows
    inf_smf_k: int = 16  # slots read per byte
    inf_smf_dk: int = 64  # half-query width
    inf_smf_pre: int = 1  # visits in which the layer learns from text (then frozen for text)
    inf_smf_t: int = 1024  # slots the question rows may change per step
    inf_smf_lr: float = 0.01  # row-wise Adam lr of the question rows' writes
    inf_smf_klr: float = 1.0  # keys / query lr = cfg.lr x this (text phase)
    inf_smf_vlr: float = 10.0  # value rows lr = cfg.lr x this (text phase)
    inf_kmi_gatew: float = 0.5  # the gate: share of the read weight that must lie on written slots
    inf_kmi_train: int = 1  # 0 = CONTROL: every memory computation as usual but its values never move (the bits question: kmi / kmg vs kmem)
    inf_rcode_hold: float = 0.1  # share of distant documents held out (their pairs are the candidates; no record states a candidate)
    inf_mdl_keep: int = 0  # 9 Dec kra92 MODEL CHANGE when on (inference.mdlkeep; needs inf_rret and inf_rti_tentative): a tentative inference is kep
    inf_mdl_n: int = 6000  # record spans measured per judgement (sampled)
    inf_mdl_cost: float = 0.0  # bits to store a link; 0 = 2 log2 (names in the store)
    inf_mdl_null: int = 0  # 9 Dec kra93: the compression keep rule also needs the saving to beat a frequency-matched null link (each partner swapped
    inf_rret: int = 0  # 14 Nov RETRACTION (MODEL CHANGE when on; cg27a_rret): at the next premises readout each written inference is judged by w
    inf_rret_q: float = 0.2  # share of each judged batch flagged (offline: wrong among the bottom 20% 0.88 / 0.93 at base 0.63 / 0.59; likelihood rati
    inf_rret_ctl: float = 0.5  # share of flagged taught inferences KEPT as control (still taught), by their own hash
    inf_rret_w: float = 0.1  # weight of the unlikelihood loss on retracted inferences' answer bytes (offline: 0.1 unlearns without harming bystanders)
    inf_rret_rows: int = 8  # unlikelihood rows a question-row step
    inf_rti_confirm: int = 0  # 14 Nov PREDICT, THEN CONFIRM (MODEL CHANGE when on; cg27a_rtc): inferences are held as predictions and written only when
    inf_rtc_pend_max: int = 400000  # pending predictions kept
    inf_rtc_unpred: int = 100  # readout control a visit: new relational facts no prediction anticipated, read and never taught
    inf_rti_evidence: int = 0  # 13 Nov EVIDENCE REPLAY (MODEL CHANGE when on): the premise statements of written inferences join the real-text replay po
    inf_rti_novel: int = 0  # NOVELTY (A and C never together in anything the trunk reads: benchmark documents, replayed spans): 1 = write only those,
    inf_rti_ctl: float = 0.0  # held-back share of written inferences by their own hash (0 = the question pool's fifth)
    inf_rti_belief: int = 0  # 28 Dec kra193 READOUT: real-text inferences answered from the compressed fact table (latent traces) behind a label-free 
    inf_rti_belief_prec: float = 0.5  # the cut: precision against the reader's own relational records of held-out documents
    inf_rti_belief_n: int = 400  # subjects per group
    inf_rti_belief_nullq: float = 0.0  # kra194: > 0 = the cut is this quantile of the null subjects' best energies (label-free), replacing the own-record cut
    inf_rti_belief_cand: int = 0  # 28 Dec kra196 READOUT: the belief path asked among co-occurring unrecorded names, on record if read elsewhere, else rank
    inf_rti_loop: int = 0  # 29 Dec kra197 READOUT (with inf_rti_belief): THE CLOSED LOOP on the store's own reading - tentative tier, fact tiers on 
    inf_rti_loop_sleeps: int = 5  # kra197: sleeps the documents read so far are split into (reading order)
    inf_rti_loop_promote: int = 1000  # kra197: promotions to the second fact tier per sleep at most (the rest wait)
    inf_rti_loop_max: int = 400000  # kra197: proposals scored at most (a document sample beyond it; evidence still counts every document read)
    inf_rti_loop_mdl: int = 0  # 29 Dec kra199 READOUT: MDL tiers in the loop (tier 2 = causal MDL gain above a threshold fixed at the first sleep; tier 
    inf_mdl_ledger: int = 0  # 28 Dec kra194 READOUT (with inf_preq): the prequential code rate visit by visit, the old domains' held-out rate, and the
    inf_distill_refuse: float = 0.0  # 12 Nov REFUSAL ROWS: share f in (0, 1) of each slot's question pool made of questions about FRESH names never read
    inf_distill_bench_recall: int = 1  # 12 Nov READOUT (with inf_bench): REAL-TEXT RECALL from the weights of benchmark relations in documents read
    inf_distill_rtx: int = 0  # 12 Nov REAL-TEXT REPLAY (with inf_bench): N > 0 = N sentences of HALF the benchmark documents read (hash; the other half
    inf_distill_rtx_align: int = 1  # 1 = + alignment of views cut from those sentences (needs inf_distill_align > 0): no labels, no templates
    inf_preq: int = 0  # 13 Nov READOUT: PREQUENTIAL BITS - held-out text of the domains read and of the NEXT domain, weights only: bits on all
    inf_store_link: int = 0  # 13 Nov STORE LINKING (ONE MODEL CHANGE): 1 = each sleep, mentions in the sentences stored since the last one are
    inf_store_link_bits: float = 3.0  # minimum compression gain (bits) for a link where letters cannot decide
    inf_store_link_n: int = 4000  # compression candidate pairs per sleep (x2 sequences)
    inf_distill_rtx_slot: int = -1  # 13 Nov: the slot benchmark sentences are replayed AND asked through: -1 = the document's assigned domain (cg27a_rtxt:
    inf_distill_rtx_title: int = 0  # 13 Nov TITLE FOR PRONOUN: 1 = replayed real sentences opening with He/She/It/They (His/Her/Its/Their) are replayed
    inf_distill_rtx_space: float = 0.0  # 12 Nov REPLAY BY STORAGE CHECK: alpha > 0 = replay probability ~ the trunk's own loss on each replayed sentence
    inf_distill_forms: int = 7  # 12 Nov: number of self-written question wordings (7 = the original set; up to 21 = + 14 more, none a test wording)
    inf_distill_forms_conc: int = 0  # 17 Nov: >0 = conclusions (not facts) taught in only the first N wordings (kcs: 21 for all; kgk's conclusions recalled 0.
    inf_distill_replay: int = 0  # 12 Nov SOURCE REPLAY: N > 0 = N stored source sentences of pool facts (and of the control fifth: read, never asked) repl
    inf_distill_replay_w: float = 1.0  # weight of the replay loss (relative to the question rows)
    inf_distill_replay_ctl: int = 1  # 1 = the control fifth's sentences are replayed too (0 = taught facts only)
    inf_distill_replay_space: int = 0  # 12 Nov SPACED REPLAY: N > 1 = a fact whose own source sentence the trunk already completes has its replay interval
    inf_distill_wake_spaced_conc: int = 0  # 11 Nov: 0 = spaced rehearsal spaces FACTS only (conclusions always rehearsed: their taught-wording check passes through 
    inf_distill_wake_selfkl: int = 0  # 11 Nov: 1 = facts answered in a taught wording held by KL to their own answer at that sleep, not cross-entropy
    inf_distill_wake_hint: int = 0  # 11 Nov: 1 = HINTED SELF-DISTILLATION instead of question rows: KL(trunk + name memory || trunk) on stored real
    inf_gate_theta: float = 0.0  # 11 Nov RHYTHM GATES (inference.distill): >0 = THETA phase gate, mean consolidation phase length in steps
    inf_gate_theta_jitter: int = 1  # 1 = stochastic phase lengths (exponential), 0 = fixed (control)
    inf_gate_theta_cap: float = 0.0  # >0 = stochastic phase lengths capped at this x the mean (no visit without replay in long phases)
    inf_gate_beta: float = 0.0  # >0 = BETA drift brake strength s: question weight x min(1, (ref / dream-KL ema)^s)
    inf_gate_beta_ref: float = 1.0  # ref = previous visit's median dream KL x this
    inf_distill_spindle: int = 0  # 1 = SPINDLE coupling: question rows only inside the sleep's repair replay burst (needs inf_distill_repair)
    inf_jx_rag: int = 1  # 11 Nov (with inf_jx): RETRIEVAL-AUGMENTED ANSWERS readout / answer mode - one JEPA-ranked stored sentence naming A befor
    inf_sleep_phase_free: int = 1  # 11 Nov: 1 = release the CUDA cache after each timed sleep phase (with inf_sleep_phases)
    inf_distill_brake: float = 0.01  # distillation: rolled back if the visited or the old domains' BPC rises by more than this
    inf_hjepa: int = 0  # 18 Dec kra149 HIERARCHICAL JEPA KEY (needs film_k > 0): 1 = the FiLM code of every block comes from the closed-form slow
    hj_warm: int = 100  # first fit after this many steps of the first visit; refit at every visit end
    hj_fast: int = 1  # 21 Dec kra163f SPEED: the key's two-stage average by an exact chunked scan (O(T x 64) per position) instead of
    hj_graphs: int = 0  # 21 Dec kra163f SPEED: keep the generation CUDA graphs (cd_graph, samp_graph) on with the key - its parameters and
    hj_res: int = 256  # reservoir of raw training windows the key is refitted on (recomputed with the current weights)
    hj_alpha: float = 0.0625  # rate of the causal two-stage exponential average that turns the slow features into the key
    hj_past: int = 16  # CCA views: mean of the last hj_past states ...
    hj_fut: int = 32  # ... vs mean of the next hj_fut states (at most a quarter of the window)
    hj_ridge: float = 0.001  # ridge on the CCA covariances (x their mean diagonal)
    hj_remap: int = 1  # map every refitted key onto the previous key coordinates (least squares on the reservoir)
    hj_detect: int = 0  # 18 Dec kra150 BOUNDARY-FREE stage A (needs inf_hjepa): 1 = KEY SWITCH DETECTOR readout - each step's key (deepest
    hj_det_thr: float = 6.0
    hj_det_run: int = 3
    hj_det_min: int = 30
    hj_switch_frac: float = 0.0  # >0: UNANNOUNCED SWITCHES (test environment): every visit after the first starts by continuing the PREVIOUS


@dataclass
class DiagConfig:
    """Readouts, probes, evaluation cadence, and runtime diagnostics."""
    log_locality: bool = True  # measure orientation clustering / damage locality / neighbour effect after each domain
    locality_k: int = 8  # nearest neighbours (by input-weight orientation) for the neighbour test
    log_every: int = 200
    head_select_eval: Tuple[Any, ...] = ()  # also evaluate with INFERRED heads: ('bytes','features') - training unchanged
    fwt_zeroshot: bool = False  # score each domain before training on it (earlier heads, inferred from bytes)
    stale_diag: bool = False  # at each domain start: overlap of the stored / dream-refreshed old-input subspaces with the
    forget_diag: bool = False  # at each domain end: which part (backbone / each block / heads / routing) lost each earlier domain
    fd_batches: int = 5
    polar_diag: bool = False  # print, once per domain, whether token angles separate old from new content (no training effect)
    noise_diag: int = 0  # >0: every noise_diag steps, gradient noise scales of the real and the dream loss (4 half-batch backward passes)
    eval_batch: int = 0  # >0: evaluation batches are stacked into forwards of up to this many sequences (same text, same result, faster)
    diag_light: bool = False  # single pass: label-free evaluation of the current domain per visit + all domains at the end (the only
    recon_diag: bool = False  # at the run end: REPLAY FIDELITY per domain - held-out BPC of a window read starting from ITS OWN snapshot vs from none
    eval_ctx: int = 0  # evaluation windows of (1 + eval_ctx) x seq_len bytes, scored on the last seq_len bytes only (long-context reading)
    gn_diag: int = 0  # >0: GRADIENT-NOISE DIAGNOSTIC every gn_diag steps: per-row (window) gradients of the real-text loss on the current batch
    profile_visit: int = 0  # >0 (GPU): torch.profiler over steps 100-110 of this visit (1 = the first domain); prints the top operations by GPU
    inf_probes: int = 150  # bytes only in closed-loop passes), bridge-centred chaining after every visit, conclusions consolidated (see inf_sleep)
    inf_probe_file: str = ''  # optional JSONL from the API probe script (natural-language chains); default: templated chains, invented names
    inf_eval_every: int = 1  # probe recall from the weights every this many visits (0: only at the end)
    inf_tp_readout: int = 0  # kra187 READOUT (with inf_premises): linear probes on the trunk's passage codes - pronoun class (subject -> possessive), 
    wake_mem_every: int = 0  # kra190 WAKE MEMORY PROFILE (readout): every N-th wake step, GPU memory allocated after each loss term, before / after th
    inf_spread_readout: int = 0  # 14 Dec READOUT (after SADL, arXiv 2611.21596): every N wake question-row steps, the spread of the trunk's states at each
    inf_index_readout: int = 0  # 14 Dec MERGE READOUTS (brain-style simplification): on the complete-then-verify questions, one index with two keys (byte
    diag_level: int = 1  # 8 Dec kra91: 0 = DIAGNOSTIC readouts off (only the core readouts the comparisons use); every diagnostic readout restores
    inf_bench_swap: int = 0  # 6 Dec kra82: readout - NAMES ARE REPLACEABLE: candidate stretches of the benchmark documents swapped for others; the tru
    inf_bench_swap_n: int = 300  # candidate mentions scored (gold names only score)
    inf_bench_swap_k: int = 8  # replacements per mention (the best fit and the median)
    inf_bench_swap_slot: int = 0  # 7 Dec kra83: 1 = SLOT-MATCHED replacements (other candidates read after the same preceding word; random ones only to fil
    inf_fm_evict_sim: int = 0  # 6 Dec kra81: readout - every ledger fact asked as if its read sentence were evicted (the gate at several confidence thre
    audit_interf: int = 0  # 6 Dec kra80: INTERFERENCE AUDIT (platypus.audit) every N-th step: each loss term's gradient alone, cosines between terms
    inf_rt_swap_n: int = 0  # 15 Dec kra138 READOUT [REAL-TEXT SWAP CONTROL]: entities named twice in documents read, renamed; reading gap on the last
    inf_rollout_diag: int = 1  # 21 Dec kra162g LEAN SLEEP (readout-only; add to inf_lean_keys): 0 = the rollout route and the GENERALISATION DIAGNOSTIC
    inf_tgrad_reps: int = 0  # 14 Nov readout: the temporal gradient split by each conclusion's trunk replay rows (consolidation or replay count?)
    inf_gpu_census: int = 0  # 30 Dec kra202 READOUT: every live CUDA tensor by shape at each visit end, before and after a full garbage collection
    inf_mquake_readout: int = 0  # 25 Nov kra55 READOUTS: MQuAKE-style edit propagation (two-hop answers of every route through an EDITED premise: NEW vs s
    inf_mquake: int = 0  # 26 Nov MQuAKE PORT (inference/mquake.py; MODEL CHANGE when > 0): N real multi-hop edit cases of MQuAKE-CF-3k-v2 planted 
    inf_mquake_path: str = ''  # the MQuAKE-CF-3k-v2.json file; empty = downloaded once from GitHub into PILE_CACHE
    inf_mquake_k: int = 3  # frames each fact is planted in (its cloze alone, 'Records show that ...', ...)
    inf_mquake_rep: int = 1  # copies of each frame
    inf_mquake_eval: int = 200  # cases read out at most
    inf_mquake_jsep: int = 0  # 27 Nov kra62c: the MQuAKE facts in their own JEPA memory instance (not the rule-world one); its readout gated by its own
    inf_mquake_jsteps: int = 0  # that memory's steps a sleep (0 = inf_jmem_steps)
    inf_bytes_bprobe: int = 0  # 6 Dec kra79: readout - word boundaries from the trunk's states on space-free text (self-taught probe); rule-world facts 
    inf_bytes_av: int = 0  # 6 Dec kra80: readout - FAMILIAR CHUNKS by accessor variety + the boundary probe outside them; rule-world facts parsed on
    inf_bytes_av_cmin: int = 20  # a chunk is read at least this often
    inf_bytes_av_minl: int = 6  # and is at least this many bytes long
    inf_bytes_av_amin: int = 5  # with at least this many different bytes before and after it
    inf_bytes_av_hmin: float = 2.0  # (the entropy version: at least this many bits of neighbour entropy on each side)
    inf_bytes_av_segmin: int = 0  # kra81: a stretch between familiar chunks read whole at least this often is not cut inside (0 = off)
    inf_bytes_bprobe_n: int = 600
    inf_bytes_bprobe_slot: int = 0
    inf_bytes_bprobe_side_steps: int = 1500  # 6 Dec kra79b: steps a sleep for the reader's own byte LM on space-free sentences
    inf_mquake_nl: int = 0  # 28 Nov kra62f: the MQuAKE memory learns the cloze sentences read with old values KEPT (recency-weighted) and is asked ho
    inf_wordfree: int = 0  # 28 Nov kra62e WORD-FREE READOUT (inference/wordfree.py; readout only): each sleep, units found in the stored sentences w
    inf_wordfree_n: int = 6000  # the most recent stored sentences read
    inf_wordfree_every: int = 1  # every N visits
    inf_wordfree_spell: float = 4.0  # bits a byte to spell a lexicon unit
    inf_wordfree_bigram: int = 0  # 28 Nov kra62j: the word-free readout also re-cuts with unit-PAIR costs (hard EM, bigram Viterbi)
    inf_wordfree_router: int = 0  # 28 Nov kra62j: H-Net's router on the trunk's own states, trained on the learned cut; scored as stored and with every non
    inf_wordfree_router_n: int = 1500  # sentences for the router readout (the newest)
    inf_wordfree_router_steps: int = 3000  # its training steps
    inf_wordfree_router_white: int = 0  # 29 Nov kra62l: the router readout on centred, standardised trunk states (the trunk's states are nearly collapsed)
    inf_wordfree_chunks: int = 0  # 29 Nov kra62n: word-free readout of NAME CHUNKS (runs of 2-4 learned units that recur, local test 12m)
    inf_wordfree_router_aug: int = 0  # 29 Nov kra62n: an MLP router on [h_t-1, h_t, h_t+1] trained also on the non-letter-deleted text (local test 11r)
    inf_wordfree_reader: int = 0  # 29 Nov kra62o: READOUT - the reader's base scheme on learned units (and name chunks) against the same reading on words
    inf_wordfree_levels: int = 0  # 29 Nov kra64: READOUT - a fast (next-state error) and a slow (state change across ~8 bytes) level on the trunk's states,
    inf_wordfree_reltype: int = 0  # 29 Nov kra64: READOUT - relation types from the trunk's states between the arguments of word-read records (k-means vs th
    inf_rtype: int = 0  # 15 Nov READOUT: RELATION TYPES FROM THE TRUNK every 2 visits (inference.reltype): k-means types of the trunk's pooled st
    inf_rtype_n: int = 60000  # records represented
    inf_rtype_k: int = 64  # types
    inf_eval_chunk: int = 128  # 11 Nov: >0 = probe evaluation's beam search and name scoring run in chunks of this many rows (0 = one pass; GPU: 128)
    inf_gauss_drift: int = 1  # 11 Nov READOUT: Gaussian (mean, covariance) drift of each layer's states on fixed stored sentences, sleep to sleep
    sim_diag: bool = False  # CROSS-DOMAIN SIMILARITY DIAGNOSTIC: every seen domain is evaluated after EVERY visit ('[allbpc]' lines: the measured
    fz_diag: bool = False  # WHERE IS THE FORGETTING (diagnostic, no effect on training): (1) every old domain's BPC after every later visit
    kl_pos_diag: bool = False  # DIAGNOSTIC (evaluation only): teacher -> live KL by position on REAL held-out old-domain text vs on dreams
    state_spec_diag: Tuple[Any, ...] = ()  # DIAGNOSTIC (evaluation only), at the end of these visits (dom ids): spectrum of each block's recurrent
    state_spec_ranks: Tuple[Any, ...] = (2, 4, 8, 16, 32)
    state_spec_rows: int = 16
    cov_diag: bool = False  # DIAGNOSTIC: real-text drift (teacher -> live KL) by byte type vs how often each type appears in real text
    feat_drift_diag: bool = False  # DIAGNOSTIC (evaluation only): per-block feature drift on real old-domain text (each visit; and since each


SECTIONS = (
    ('model', ModelConfig),
    ('optim', OptimConfig),
    ('replay', ReplayConfig),
    ('inference', InferenceConfig),
    ('diag', DiagConfig),
)
