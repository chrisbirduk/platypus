"""Config: every option with its default; the base domains and their difficulty."""
import math
import torch


class Config:
    vocab=256; d_model=384; d_state=384; n_layers=4   # bigger base (diagnostic: capacity-starved)
    d_state_max=2048        # widening cap (raised: all domains incl. later ones get fresh room)
    widen_chunk=64          # units added per widening
    widen_per_difficulty=512  # units per unit of (difficulty - easiest)
    lock_after_domains=2    # accumulate distinctness reference over this many domains (prose cluster) before locking
    seed=0                          # set per run by the driver at the bottom
    threshold_mode='relative'       # 'layer' = drive vs layer mean (v2); 'relative' = drive vs the unit's own typical drive
    channel_thresholds=False        # B/C: thresholds on every d_model channel too (embeddings, pos, LayerNorms, residual writes)
    route_mode='forward'            # 'forward' (B), 'write' (write-only routing), 'none' (no distinctness routing)
    route_writes=False              # derived from route_mode in run()
    gate_mode='threshold'           # 'threshold' = independent per-unit sigmoid (B); 'competitive' = impedance competition
    write_budget=0.20               # competitive: fraction of units (per layer) written each step - the lowest-impedance path
    comp_temp=0.05                  # softness of the budget cutoff
    comp_floor=0.0                  # write for units outside the budget (0 = eliminated)
    unit_budget=None                # competitive budget for state/MLP units (None -> write_budget)
    channel_budget=None             # competitive budget for channels/embeddings (None -> write_budget)
    channel_gate_mode=None          # 'threshold' or 'competitive' for channels/embeddings (None -> gate_mode)
    route_width=0.1                 # write-route selectivity: exp(-(distinct-affinity)^2/width)
    hebb_rate=0.01                  # affinity drift toward the distinctness of content that drives each unit
    log_locality=True               # measure orientation clustering / damage locality / neighbour effect after each domain
    locality_k=8                    # nearest neighbours (by input-weight orientation) for the neighbour test
    drive_ema=0.99                  # smoothing for each unit's typical drive (relative mode)
    drive_ref='ema'                 # SIGNAL 1: 'ema' (D) | 'slow' | 'max' | 'peak'
    drive_slow=0.9995               # slow EMA of raw drive ('slow'/'max')
    peak_decay=0.9998               # decay of the running peak of the fast EMA ('peak')
    use_sens=False                  # SIGNAL 2: loss sensitivity on earlier domains raises thresholds
    sens_alpha=1.0                  # weight of sensitivity relative to usage importance
    theta_dist='uniform'            # base impedance distribution: 'uniform' | 'lognormal' | 'bimodal' | 'constant'
    theta_sigma=0.5                 # lognormal spread
    theta_reserve=0.3               # bimodal: fraction of hard-to-write reserve neurons
    emb_thresholds=True             # gate embedding/position columns (with channel_thresholds)
    imp_transform='relu'            # 'relu' (D) | 'raw' | 'sqrt' | 'log' | 'rank'
    imp_top=0.2                     # 'rank': fraction of neurons made important per domain
    imp_decay=1.0                   # importance kept per domain end (1 = permanent)
    imp_revisit=None                # REVISIT-AWARE WRITE GATES (repeated passes): None = importance and sensitivity add up per VISIT (a revisited
    imp_combine='sum'               # how the domains' importances combine: 'sum' = add up per visit (original); 'max' = each domain keeps ONE
    imp_recency_tau=0.0             # with imp_combine='max': RECENCY - a domain's protection is weighted c + (1-c) exp(-age/tau), age = visits
    imp_recency_floor=0.5           #   since it was last trained (0 = the very next visit): fresh writes fully protected, consolidated ones at c
    imp_floor=0.0                   # GUARANTEED PLASTICITY: in every group the least-important imp_floor share of neurons gate as if fresh
    imp_online_every=0              # >0: grow importance DURING a domain every N steps
    log_every=200
    orth_gate=False                 # ORTHOGONAL-GATED UPDATE: threshold gates only the in-old-subspace part of writes
    og_energy=0.5                   # old-subspace energy protected (0.5 = the dominant shared directions)
    og_in=0.0                       # in-subspace part written at gate*og_in (0 = removed, 1 = gated as usual)
    og_orth='gate'                  # orthogonal part: 'gate' (usual threshold gate) or a fixed strength (1.0 = free)
    og_orth_boost=1.0               # orthogonal part written at min(gate*boost, 1)
    og_common=1.0                   # extra write scale for common-mode params (biases, LayerNorm, beta) once old domains exist
    og_common_always=False          # apply the common-mode scale even without orthogonal gating
    replay_buffer_batches=0         # >0: dedicated replay store of this many batches per domain (else the small prior_buffer)
    shared_head=False               # one output head shared by all domains (instead of one per domain)
    head_select_eval=()             # also evaluate with INFERRED heads: ('bytes','features') - training unchanged
    fwt_zeroshot=False              # score each domain before training on it (earlier heads, inferred from bytes)
    gate_start_domain=0             # no write gating before this domain index (1 = first domain ungated)
    hs_alpha=0.1                    # byte-pair count smoothing
    hs_temp=1.0                     # posterior sharpness (scales the cumulative log-likelihood)
    dual_rate=False                 # FAST/SLOW WEIGHTS in every gated param (from domain 2)
    shunt=False                     # SHUNT & CONSOLIDATE: interfering (old-subspace) part of writes kept in a shunt store,
    shunt_every=200                 # steps between consolidations (make it divide steps_per_task: last one at domain end)
    shunt_batches=4                 # recent current-domain batches used for distillation
    shunt_T=1.0; shunt_old_weight=1.0
    shunt_mode='subspace'           # 'subspace' = only the interfering part goes to the shunt; 'all' = all new learning (fast store)
    shunt_consol='periodic'         # 'periodic' = separate distillation bursts; 'continuous' = old memories (main weights)
    shunt_kl_mode='fixed'           # 'fixed' | 'learned' (per-old-domain weight learned, uncertainty weighting) | 'confidence'
    dream=False                     # DREAM PROBES (no stored data): each old head samples text from the MAIN weights (which
    dream_n=64; dream_len=128; dream_batch=8; dream_weight=1.0; dream_temp=1.0
    dream_adapt=False               # ADAPTIVE dream weight per old domain: multiplied by exp(lr*(dreamKL/target-1)) each
    dream_rollback=False            # DAMAGE ALARM + ROLLBACK: the shunt is snapshotted every rb_every steps; if an old domain's
    topic_mode=False                # DYNAMIC TOPICS (no domain labels in training): the byte-context topic tracker spawns topics
    og_dream_n=16                   # statistics go stale at the upper blocks); covariance = mix*dream + (1-mix)*stored
    recon_blocks=(2,3)              # of recon_blocks, each layer's output on an old domain's dreams is pulled back towards what
    recon_lr=0.1     # the main weights produce: W += lr*(v_old - W k)k^T / (N*mean|k|^2), k = live layer input
    recon_layers=('Wk','Wv','gate','Wout','mlp_in','mlp_out')   # v2: correct only these layers (output projections: Wout, mlp_out)
    recon_new_energy=0.5
    recon_cap=1.0                   #  (4) robust weight 1/(1+KL_t/cap) per dream token (as the dream KL): degenerate dreams count less
    recon_sleep=0                   #  (3) >0: no corrections during training; this many SLEEP steps at the end of each domain,
    stale_diag=False                # at each domain start: overlap of the stored / dream-refreshed old-input subspaces with the
    lr_sched=None                   # LEARN EACH DOMAIN BETTER: 'cosine' = per-domain warm-up (lr_warmup steps) then cosine decay
    lr_warmup=50; lr_min_frac=0.1   # to lr_min_frac x lr by the domain's end (re-warmed at every new domain)
    dream_decay=0.0                 # >0: dream weight falls linearly over each domain to (1 - dream_decay) x dream_weight
    dream_recency=None              # SYSTEMS CONSOLIDATION - dreams guard RECENT memories: old domain d's share of the dream budget
    dream_graduate=None             # domains of age >= this GRADUATE: dream share dream_grad_floor (0 = no dreams, structural
    dream_grad_floor=0.0            # protection only; >0 = occasional maintenance dreams)
    block_auto=False                # use the attribution to set each block's write strength automatically: blocks whose damage
    block_write=None                # e.g. (1,1,0.5,0.5): write strength per block once there is something to protect
    forget_diag=False               # at each domain end: which part (backbone / each block / heads / routing) lost each earlier domain
    fd_batches=5
    logit_cap=0.0                   # ARCHITECTURE: >0 soft-caps every head's logits at +-logit_cap (cap*tanh(z/cap))
    gate_ln=False                   # ARCHITECTURE: the SSM output gate reads LayerNorm(x) instead of the raw residual x
    dream_cap=0.0                   # >0: ROBUST dream KL, per-token KL -> cap*log(1+KL/cap) (bounded influence of outliers)
    dream_refresh=50                # every N steps, dream_batch fresh sequences replace the oldest in one old domain's pool
    cross_lr=0.01; cross_min=-1.0; cross_max=2.0
    pg_mode=None                    # POLARISATION gating of weight writes: None | 'weight' | 'proj' | 'proj_uniform' | 'proj_seqnov'
    polar_diag=False                # print, once per domain, whether token angles separate old from new content (no training effect)
    data_free=False                 # NO stored samples: sensitivity from each domain's last live batches, orthogonal
    cov_every=10; cov_tokens=512    # data-free covariance sampling: every N steps, token subsample size
    reserve_mult=0                  # 0 = off (growth as before); 16 = x16 state and MLP units allocated at init
    init_state_mult=2.0             # initially active state units = d_state * this (2.0 ~ first-domain width of the growth runs)
    init_mlp_mult=1.0               # initially active MLP units = 2*d_model * this
    mix_heads=1                     # MIXER: number of delta-rule heads (keys normalised per head; d_state split evenly)
    mix_head_dim=0                  # MIXER: >0 = head dimension cap instead of a fixed head count: each block uses the largest head dim <= this that
    lean_stats=False                # SPEED: skip the per-forward unit / MLP / channel drive statistics (only the write gates, growth and importance
    muon_gram=False                 # SPEED: Gram Newton-Schulz for Muon (iterate on the n x n Gram matrix, one restart, fp16 GEMMs) for weights with aspect >= 2
    sleep_kmax_pass=()              # per-pass dream floor, e.g. (3,4,5,6,6): while every old domain is under budget, dream every k-th step in pass p
    noise_diag=0                    # >0: every noise_diag steps, gradient noise scales of the real and the dream loss (4 half-batch backward passes)
    dream_mom=0.0                   # DREAM MOMENTUM beta (>0): running average of the trunk's dream-loss gradient (split from the real rows' at no
    kf_dream=0.0                    # LIVE OLD-DOMAIN KEYS (0..1): Kalman input factors mixed with the dream rows' CURRENT input factor (the old domains'
    kf_dream_every=200              #   kf_dream_stride-th dream step (merged forward, input side only)
    kf_dream_stride=3
    sleep_fixed=0.0                 # >0: OPEN LOOP - constant sleep pressure (the GPU loop sat at sleep_pmin 0.5 all run) and the per-pass dream floor
    head_dream_k=False              # True: old heads (gradient only on dream steps; Adam skips them otherwise and cancels the x k weight) step k x
    mix_precond=0.0                 # >0: PRECONDITIONED DELTA RULE (diagonal RLS write, cf. OSDN 2026): each write uses the key rescaled per feature by
    mix_precond_chunk=0             # >0: the preconditioner's statistics are updated once per block of this many positions (block c uses the keys of
    mix_precond_detach=False        # True: no gradient through the preconditioner (D and the normaliser are statistics): a linear rescale of the keys
    kf_share_a=False                # True: Linears reading the SAME input (Wk, Wv, Wb, Wa, gate) share one input-covariance computation in the hooks and
    muon_mom_dream=0.0              # >0: SPLIT MOMENTUM - the dream part of the trunk gradient (row-split weight gradient) gets its own Muon momentum
    kf_rank=0                       # >0: LOW-RANK + ISOTROPIC whitening factors: top kf_rank eigen-directions kept, the rest of the spectrum replaced by its
    bank_hold=0                     # >0: the first bank_hold rows of every bank are never trained on; at each visit end [bank holdout] prints the
    dream_lazy_rows=False           # SPEED: the dream decision (closed loop / drift budget) is taken BEFORE the merged forward, so on skipped steps
    ema_every=1                     # SPEED: tail average + averaging pull applied every k steps with k-fold rates (same horizon; 1 = every step)
    mix_beta_tok=False              # MIXER: per-token, per-head write strength beta_t = sigmoid(W_b h) (starts at the old constant)
    mix_conv=0                      # MIXER: >0 = short causal depthwise convolution of this width on keys/values(/queries)
    mix_query=False                 # MIXER: separate query projection (starts as a copy of the key projection); output read
    mix_query_chunk_mb=1024         # 14 Dec (kra127 GPU OOM at visit 2): the query path solves T x T per batch row group of at most this many MB a tensor, checkpointed (0 = one group)
    mix_beta_max=1.0                # REFLECTIONS: write strength beta_t = mix_beta_max * sigmoid(.); 2.0 lets I - beta k k^T reach a Householder
    cons3=False                     # THREE TIMESCALES (Benna-Fusi-style chain): shunt (fast) -> MID store -> main (slow). At each domain end
    cons3_age=2                     # Old domains visited >= cons3_age domains ago (graduated) are held to - and dream from - the SLOW
    n_passes=1                      # REPEATED PASSES over the whole domain sequence (revisits train the domain's own head; protection
    extra_domains=()                # further Pile subsets appended after the base five (pile_set_name values)
    nov_pool=0                      # NOVELTY RESERVE: number of closed MLP slices per block (0 = off). A slice opens only on a visit whose text is
    nov_frac=0.25                   # slice width as a share of the active MLP width (2 d_model init_mlp_mult)
    nov_token=False                 # PER-TOKEN gate: each slice fires only on positions whose n-gram (table nov_table, either hash) was rare
    lean=False                      # LEAN RUN: minimal evaluation - every domain is scored only at the end of each pass (current domain after each
    no_revisit=False                # TRAINING TEXT NEVER REVISITED: each visit reads its shard as non-overlapping windows in random order, each window
    eval_batch=0                    # >0: evaluation batches are stacked into forwards of up to this many sequences (same text, same result, faster)
    pass_shard_bytes=4_000_000      # with pass_fresh_data: training text per domain per pass (one shard per pass)
    pass_fresh_data=False           # with n_passes > 1: every pass trains on UNSEEN text - each domain's training text is collected n_passes times
    mix_align=False                 # 29 Dec kra198 MIXER MODEL CHANGE (needs mix_query): PREFIX-ALIGNED WRITE - the memory stores (k_{t-1}, v_t) and is read after the
    mix_dual=False                  # 29 Dec kra201 MODEL CHANGE: each delta-rule head writes a learned per-step mix of the same-step and the prefix-aligned key (separate-query path)
    mix_dual_bias=0.0               #   kra201: starting gate bias (0 = half and half; large = same-step)
    pre_rec=''                      # 30 Dec kra202 MODEL CHANGE: a recurrent layer between the byte embedding and the first block ('' off, 'gru', 'scan'); output starts at zero (platypus.prerec)
    pre_rec_bias=2.0                #   kra202 'scan': starting bias of the decay gate (sigmoid(2) = 0.88)
    inf_epi_half=0                  # 30 Dec kra202 MEMORY: keep the episodic memory's key and value tables in float16 on the GPU (read in float32)
    inf_grad_harm_mdl=0             # 30 Dec kra203 MDL RESET: each old domain's private parts (FiLM code, private n-grams) judged in bits: saving over the text read vs parameter cost (0 off, 1 readout, 2 MDL decides)
    inf_cons_gate_transitive=0      # 30 Dec kra203 REPLAY GATE: an own-note premise counts through the read premises of the conclusion it records (at most 3 notes deep); 0 = readout only
                                    #   write with the query (Falcon, arXiv 2608.27763); local toy, separate query, new fact read in context about 2x the same-step write
    mix_decay=False                 # MIXER: per-token, per-head DECAY (Gated DeltaNet): S_t = a_t S_{t-1} + beta_t (v_t - a_t S_{t-1} k_t) k_t^T,
    mix_decay_bias=-8.0             #        log a_t = -softplus(W_a h + b); starts at a ~ 0.9997 (almost no forgetting inside a sequence)
    stat_every=25                   # SPEED: host-side diagnostics (worst dream etc.) only every this many steps
    amp=None                        # SPEED: 'bf16' = blocks run under bfloat16 autocast (delta-rule solve, norms, heads stay fp32)
    timing=True; timing_every=10    # SPEED: per-phase wall-clock per step, measured on regular steps (step % timing_every == 3)
    mix_chunk=0                     # >0: CHUNKED delta-rule solve (chunks of mix_chunk positions, state passed between chunks) instead of the full T x T
    mix_lowp=False                  # True (GPU, with mix_chunk): the chunked solve's two d x d-sized state products per chunk in bf16 on tensor cores; the
    mix_kernel='torch'              # 'fla' = Triton chunked Gated DeltaNet kernel (flash-linear-attention) for the delta-rule solve, via
    fast_teacher=False             # FROZEN TEACHERS: the main weights (live minus shunt) and, with three timescales, the slow weights (minus
    fast_kl=False                   # FUSED OLD-HEAD KL: all old heads stacked into one matrix -> one matmul / softmax for every old domain
    fast_dreams=False               # RECURRENT DREAM SAMPLER: dreams generated token by token with the recurrent form of the mixer (O(T)
    borrow_w=0.0                    # FORWARD BORROWING: the CURRENT head also learns from old domains' dreams (soft targets = the old teacher), each
    borrow_mode='posterior'         # 'posterior' = relevance from the label-free posterior; 'grad' = BORROW ONLY IF IT HELPS: every borrow_check steps,
    borrow_check=25
    borrow_first=False              # borrow only on a domain's FIRST visit (when it has the least data of its own)
    em_w=0.0                        # RESPONSIBILITY-WEIGHTED LEARNING (EM): old heads (readouts only, features detached) learn from the CURRENT
    dream_stack=False               # FASTER STREAM GENERATION: every row of a refill (warm and cold streams, every teacher) in ONE recurrent loop -
    fast_dream_chunk=256            # max sequences per sampler call (memory: recurrent state per block = rows x d_state^2 / heads)
    dream_cache=False               # CACHED DREAM TARGETS: the teacher log-probabilities computed while sampling are stored with each dream
    diag_light=False                # single pass: label-free evaluation of the current domain per visit + all domains at the end (the only
    emb_shunt=False                 # 1. EMBEDDINGS IN THE SHUNT: byte/position embedding changes are tracked in the shunt like the blocks', so the
    surprise_mod=False              # 2. SURPRISE-MODULATED WRITES (predictive coding / neuromodulated plasticity): each block's update is scaled by
    cons_chain_keep=0.75            #    domain end L1 <- (1-r1) L1 + shunt, L2 <- (1-r2) L2 + r1 L1, ..., the slow weights get r_K L_K. Each old domain
    gate_dream_relax=0.0            # RESIDUAL GATES: each unit's write gate is opened by relax x c_u, c_u = min(1, the unit's mean |activity| on
    joint_train=False               # REFERENCE: JOINT TRAINING - every batch mixes rows from ALL domains (each row through its own head, so every
    lwf_posterior=False             # POSTERIOR-WEIGHTED CURRENT-BATCH KL (the exact minimiser of the KL-proximal objective is the density-weighted
    lwf_post_floor=0.1              #   mixture f* ~ rho_new q_new + lambda rho_old f_old): each old head's per-token KL is weighted by
    dream_onpolicy=0.0              # ON-POLICY DREAMS (GKD / self-distillation): this share of every dream batch is sampled from the LIVE network (old
    dream_burnin=0                  # DREAM BURN-IN: the KL on dreams ignores the first dream_burnin positions (they start from a newline with no
    feat_anchor=0.0                 # FEATURE ANCHORING: weight of a relative-MSE term matching block feat_anchor_block's output on DREAMS to the
    feat_anchor_block=2             # frozen teacher's (function-space protection inside the layers that forget; dreams only, so the new domain is free)
    dream_pool_mult=1.0             # LARGER DREAM POOLS: every old domain's pool (and initial generation) x this, same per-step dream batch -> each
    dream_stream=False              # CONTINUOUS DREAM STREAMS: instead of pools, parallel per-domain streams from the frozen teacher; every chunk = a
    dream_stream_prompt=64          #   dream_stream_prompt-byte prompt (the tail of the stream's previous chunk: mid-text, like a real window start; no KL)
    dream_stream_block=100          #   + fresh bytes up to dream_len; chunks for the next dream_stream_block steps generated in one batched call; each
    dream_every=1                   # >1: the dream KL (and dream borrowing) only every dream_every steps, weight x dream_every (Adam's momentum
    share_mode=None                 # ADAPTIVE DREAM SHARES (dream bank): 'drift' = old domain d's share of the dream rows ~ EMA of its dream KL (how far it is
    dream_temp_low=1.0              # v9.8 cg10: dream temperature for LOW-ENTROPY domains (BPC on the first visit's last real batches below dream_temp_bpc),
    dream_temp_bpc=0.0              #   decided once at the first visit (no real text read later); 0 = off
    share_floor=0.3                 #   share_mode 'sim': SIMILARITY-WEIGHTED REPLAY (McClelland et al. 2020) - old domains' dream rows ~ their relevance to the
    share_reweight=False            # True: rows reweighted by (1/n_old)/p_d - same objective as equal shares, only the sampling changes
    dream_reuse=False               # with dream_every=k: the dream term at NORMAL weight on its steps (own forward/backward), its gradient cached and
    bank_rec=False                  # dream bank written with the RECURRENT sampler (O(T): needed at 1024-byte windows) from the visit-end weights
    bank_chunk=512                  # rows per recurrent-sampler call when writing the bank (memory: rows x the recurrent state)
    anchor_mode=None                # LONG-MEMORY ANCHOR on the dream rows (added to the usual KL to the visit-start teacher):
    anchor_replace=False            #   True: the anchor's log-probabilities REPLACE the visit-start teacher's targets (one KL, not two)
    state_prior=False               # PER-DOMAIN INITIAL DELTA-RULE STATE: every block's memory starts each sequence from a learned
    lsmem=False                     # EXACT LEAST-SQUARES MEMORY: a linear map M[d] from FIXED random n-gram keys (orders 1..lsm_orders, hashed,
    dream_head_grad=None            # None: old heads frozen in the dream KL (only the trunk is pulled back); 'both': old domains' heads ALSO
    proj_lambda=0.0                 # >0: CLOSED-FORM PROTECTION (OWM / gradient projection): each trunk Linear keeps an EMA covariance C of its
    proj_eps=0.05                   #   covariance EMA rate per collected dream batch
    proj_nodream=False              #   True: no dream KL at all (dreams only feed the covariance)
    ngp=()                          # PRIVATE PER-DOMAIN N-GRAM ROWS, e.g. (2,3,4): each domain has its own small hashed n-gram tables whose vector is
    ngp_rows=4096
    inf_cons_gate_bridge=0          # 1 Jan kra207 (with inf_cons_gate): 1 = BRIDGE readout (passed / held by the bridge's rarity); 2 = a conclusion through a COMMON bridge
                                    #   (3 = kra208: a common bridge is refused outright)
    inf_mquake_beam=0               # 1 Jan kra208 readout: MQuAKE multi-hop with a beam of this many candidates per hop (3 suggested), beside the greedy readout
    inf_alias=0                     # 1 Jan kra208 NAME MERGING (coverage prototype): 1 = readout, 2 = a short form and the ONE long form it starts or ends, sharing
    inf_alias_k=2                   #   >= inf_alias_k partners, have their sentence lists joined in the name index
    inf_xsent_link=0                # 1 Jan kra208 LINKS ACROSS SENTENCES (coverage prototype): 1 = store a one-name sentence joined to the sentence before it when that
                                    #   names exactly one other entity; 2 = also, the gate counts such a premise only when read in >= 2 windows
    inf_grad_harm_pu_perm=0         # 1 Jan kra208 (with inf_grad_harm_pu): after this many private-unit resets a slot's private trunk units are OFF FOR GOOD (0 = never)
    inf_cons_gate_contra=0          # 1 Jan kra207 (with inf_cons_gate): 1 = CONTRADICTION readout; 2 = a conclusion whose two premises give one (subject, relation)
                                    #   of a relation learned single-valued two different objects is held (a conflict, not a chain)
    inf_cons_gate_drop=0            # 1 Jan kra208 (with inf_cons_gate 1): 1 = a held-back conclusion is freed in the same sleep (no waiting for later support)
    inf_cons_gate_bridge_x=4.0      #   (every bridge token seen in > x * inf_df windows) needs twice the support per premise
    inf_cons_gate_ttl=0             # 31 Dec kra206 MODEL CHANGE when > 0 (with inf_cons_gate 1): a conclusion held back this many visits without being confirmed is dropped (freed)
    inf_grad_harm_pu=0              # 31 Dec kra206 MODEL CHANGE when 1: the harm rule also switches off an old slot's PRIVATE TRUNK UNITS and resets them when that helps by the margin
    inf_trunk_bind=0                # 31 Dec kra205 READOUT: trunk binding on the referent minimal pairs (key / value separation, query routing, pronoun binding)
    ngp_rank=0                      # 31 Dec kra204 MDL: private n-gram rows of this width + one projection per domain (0 = full model width, as before)
    infer_ctx=False                 # LABEL-FREE CONTEXT: at each visit the domain is NOT given - the first infer_batches batches are scored by every existing
    infer_batches=4                 #   slot (head + private rows); a revisit of the best slot if its BPC is within infer_delta of that slot's reference
    infer_gap_eps=0.0               # cg13: >0 = GAP RULE when every slot is used (see infer_slot_rep); 0.1 replays 10/10 on cg9 and cg10
    infer_proto_guard=0.15          # cg13: with the gap rule, a clear prototype overrides only within this many bits of the lowest BPC (cg13 CPU
                                    #   check: 0.28 bits off -> wrong; cg9 / cg10 replays stay 10/10 at 0.15)
    infer_tiebreak=True             # cg13: False = no prototype tie-break between two slots within 0.1 bits (cg10: a near-tied prototype sent PubMed
                                    #   into the USPTO slot, USPTO forgot +0.171; replayed on cg10 routing without it: 19/20)
    infer_delta=0.3                 #   (its BPC at the end of its last visit), else a NEW slot. Heads, private rows, banks, dreams all follow the slot
    infer_rep=False                 # v9.8 cg9 REPRESENTATION ROUTING (with infer_ctx): every slot keeps a PROTOTYPE, the mean top-block output on its visit's last
                                    #   batches (read through that slot's own codes / private units); the candidate slot is the nearest prototype (1 - cosine,
                                    #   the new batches read through each slot); REVISIT if it is clearly nearest (distance <= infer_margin x the second nearest)
                                    #   AND its BPC is within infer_delta_rep of its reference, else a NEW slot (cg8: the representation jump flagged every
                                    #   revisit, the loss jump only half; the loss jump flagged every new domain)
    infer_margin=0.6
    infer_drift_fix=0               # cg20x ROUTING FIX: slot gaps corrected for trunk drift, measured on each slot's own dream-bank rows (see route_fix)
    infer_proto_gap=0.0             # cg14d: >0 = with the gap rule, a clear prototype overrides only if ITS slot's BPC is within this many bits of that slot's
                                    #   own reference. All 4 overrides so far: correct ones (Gutenberg) +0.013 / +0.088 / +0.102, the wrong one (cg14 visit 14:
                                    #   PubMed -> USPTO's slot, the gap rule had picked PubMed's own slot at -0.022) +0.417 -> 0.25
    infer_delta_new=0.0             # cg13c: revisit threshold used ONLY while slots are still free (0 = use infer_delta). cg13b visit 3: PubMed +0.290
                                    #   with agreeing prototypes merged into Wikipedia's slot under 0.3. All logged free-slot decisions: correct revisits
                                    #   gap <= 0.105, new domains >= 0.22 (FreeLaw 0.22-0.235, PubMed 0.243-0.29, StackE 0.40-0.45) -> 0.16 sits between
    infer_contrast=0.0              # 19 Dec kra156 CONTRAST RULE (slots free): revisit the lowest-BPC slot if it beats the next best by >= this many bits, else new
    pass_shuffle=False              # passes after the first visit the domains in a fresh random order (seeded): routing cannot rely on the order
    ctx_carry=False                 # CONTINUOUS CONTEXT: every batch row is a lane that reads its part of the shard in order, and each block's delta-rule
    ctx_lanes=False                 #   control: the same lanes (consecutive segments) without carrying the memory
    ctx_bptt=1                      # WRITE-PATH TRAINING ON REAL TEXT (with ctx_carry): every training row is K = ctx_bptt CONSECUTIVE segments of its lane
    real_w_pass=()                  # REAL-TEXT LOSS WEIGHT PER PASS, e.g. (1.0, 0.0): in pass 2 the weights get NO gradient from the real text's labels (the
    recon_w=0.0                     # REPLAY TRAINING (memory as a CONDUIT): with real-text gradient on, recon_rows windows per step are encoded into their
    recon_rows=8                    #   end-of-window delta-rule memory (differentiable) and the model is trained to REGENERATE each window starting from its
    recon_mark=False                # REPLAY TRAINING v2 (harness encoder/decoder): each of recon_rows random cd_seg-byte SEGMENTS is encoded into its
    cd_w=0.0                        # CONDUIT REPLAY (Stage C, the harness recipe): in passes whose real_w_pass is 0, cd_rows random cd_seg-byte segments of the
    cd_rows=16                      #   current real batch are encoded into delta-rule traces by a FROZEN teacher (the visit-start weights), replayed free-running
    cd_seg=64                       #   from the trace (cd_mark, temperature cd_temp), checked for EXACTNESS by re-encoding the replay (trace mismatch <= eps; up to
    cd_tries=4                      #   cd_tries draws for the inexact rows), and the student learns the teacher's trace-conditioned targets reading the replay as
    cd_temp=0.7                     #   ORDINARY text (KL, weight cd_w; inexact rows count 1/4). The weights never get a gradient from the real bytes.
    cd_mark=1                       #   segments (the numerical floor of the kernels)
    cd_chain=1                      # conduit: windows of cd_chain x cd_seg bytes, each sub-segment with its own trace, joined for the student
    cd_ngp_frozen=False             # conduit student pass reads the private n-gram rows without training them (10x lr: they blew up)
    cd_fac=False                    # FACTORED TRACES: a segment's memory kept as its per-token write terms (U, K) with S = U^T K, exact (the
                                    #   carry path's own end-state sum, unsummed): 2 x T x dh numbers per head instead of dh^2 (41x smaller at
                                    #   8-byte segments); the replay reads S k = U^T (K k); the exactness test compares states through Gram matrices
    cd_lr=1.0                       # conduit update scale: conduit-only steps move the weights by cd_lr x a normal step (Muon + clipping make the
                                    #   step size independent of the loss scale); on dream steps the conduit loss is scaled by cd_lr instead.
                                    #   < 0: AUTO = min(1, conduit bytes / real batch bytes)
    cd_gen_chunk=1024               # conduit replay generated in chunks of this many segments (x tries) - bounds memory at full-window volume
    vp_nreal=True                   # False: no closed-form head refit on the real labels in passes with real_w_pass 0 (closes the label leak)
    cd_inc=False                    # INCREMENTAL REPLAY GENERATION: each new byte runs the local-filter block over the prefix (or the last
                                    #   cd_inc_win bytes) and the memory blocks over the NEW byte only, their memory carried from the previous
                                    #   byte (exact: the same arithmetic as the full-prefix pass); the generation logits are the teacher targets
    cd_inc_win=0                    #   > 0: window of the local-filter block (must cover its width + the n-gram orders); 0: the whole prefix
    cd_greedy=False                 # first try GREEDY for every segment; the remaining cd_tries - 1 tries SAMPLED, only for segments still inexact
    cd_eps_every=50                 # the self-mismatch tolerance re-measured every cd_eps_every conduit steps (cached in between)
    cd_skip_real=False              # conduit steps (real_w 0): the zero-weighted real-text loss gets no trunk backward (features without grad)
    cd_recon_w=0.0                  # > 0: REPLAY TRAINING ON EXACT REPLAYS in conduit passes: cd_recon_rows exact replayed segments are encoded by the
    cd_recon_rows=16                #   LIVE model (gradient into the encoder) and decoded [mark] + segment[:-1] -> segment from that memory, as in pass 1;
    cd_fok=False                    # v7 CONFIDENCE GATE (parallel sampled tries): each try's confidence = sum log p(chosen byte) during generation; a
    cd_fok_far=0.005                #   piece whose most confident try clears its domain's threshold is accepted WITHOUT the re-encode check; uncertain
    cd_fok_chk=0.05                 #   pieces + a random cd_fok_chk share of confident ones are checked; threshold = lowest confidence with <= cd_fok_far
    cd_fok_min=20000                #   inexact tries above it among the checked tries (after cd_fok_min checked tries for that domain)
    cd_fok_1try=0.0                 # > 0: ONE try per piece once the domain's running exact share reaches this (two below it)
    cd_runs=False                   # v7 EXACT RUNS: where an exact run follows an inexact piece, the student's memory is RESET cd_run_skip bytes into
    cd_run_skip=7                   #   the run (log decay -30), once the local-filter block's 7-byte reach (filter width 4 + n-grams up to 4) lies inside
                                    #   the run; the run's first cd_run_skip + 1 bytes do not teach. Nothing before the run reaches later positions
    cd_runs_any=False               # v9h (with cd_runs): reset after EVERY inexact piece (partial-credit prefixes get clean context too)
    cd_runs_mask=False              # v9 FIX 1 (with cd_runs): each exact run after an inexact piece is read as its OWN CLEAN SEGMENT - the local filter
    cd_run_excl=0                   #   and the n-gram contexts do not reach across the run start, the memory is reset AT it; the run's first byte (+
                                    #   cd_run_excl more) does not teach. Replaces the cd_run_skip dead zone (one whole 8-byte piece per run start)
                                    #   update no longer shrinks when few positions teach
    cd_lr_teach=False               # v9 FIX 2b: the conduit step scaled by the share of positions that teach (parameter interpolation, as cd_lr)
    cd_reuse=1                      # v9 ROUTE 3: replays generated every cd_reuse-th conduit step; the steps between learn again from the last batch
    cd_repair=False                 # v9e: GREEDY first try + key-row error localisation + cd_repair_n repairs at the first wrong byte
    cd_repair_n=1                   #   repairs per piece (each excludes the byte found wrong, greedy after it)
    cd_hint_frac=0.0                # cg12b HINTS (local hint test: readable traces 81 -> 281 of 300): when a piece's trace is written, the true
                                    #   bytes at the lowest teacher-forced margins (trace-conditioned, true prefix) are stored with it, cd_hint_frac
                                    #   of all bytes per conduit call; replays are generated with those bytes forced. Verification is unchanged
                                    #   (the whole piece is re-encoded and key-checked), so a hinted piece still has to reproduce its trace
    cd_hint_piece=2                 #   at most this many hints per piece
    cd_hint_adapt=0.0               # cg13: >0 = hint budget per call = this x the teacher-forced wrong bytes (one host read per call), clamped to
    cd_hint_min=0.02                #   [cd_hint_min, cd_hint_max] of the replayed bytes (replaces cd_hint_frac)
    cd_hint_max=0.08
    cd_partial=True                 #   (with cd_repair) the key-verified prefix of an inexact piece teaches (partial credit)
    cd_keytol=0.02                  #   key-row tolerance floor (relative row distance); max(this, 10 x the re-encode noise)
    cd_first_block=False            # v9e: checks re-encode only up to the first delta block; exact iff no key row differs (with cd_repair)
    cd_floor_lo=0.0                 # v9e LOW-EXACT FLOOR (cd_floor_hi > cd_floor_lo): conduit weight 0 at a running verified-position share
    cd_floor_hi=0.0                 #   <= lo, full at >= hi, linear between
    cd_floor_every=4                #   at weight 0: only every this-many-th conduit call generates (to keep measuring), the others skip
    cd_buf=0.0                      # v9f REPLAY BUFFER: share of each pass-2 conduit step's windows taken (at random) from a short-lived buffer
    cd_buf_visits=2                 #   of OTHER domains' verified replay windows, kept for this many later visits
    cd_buf_detach=False             # v9g: buffered windows read with their domain's head + private units DETACHED (they train the shared trunk only)
    cd_graph=False                  # SPEED: conduit replay generation recorded as CUDA GRAPHS (one per byte position and batch size; replayed with one
                                    #   launch instead of hundreds). The SAME model forward as the eager path (same kernels for the same batch size);
                                    #   only the launching changes. Startup + periodic self-checks against the eager forward; any failure -> eager.
    cd_graph_pad=True               #   pad variable batch sizes (the repair pass) up to a power of two (the extra rows copy row 0 and are discarded),
                                    #   so a few graphs cover every size. False: only exact batch sizes, recorded after cd_graph_min uses (bit-identical
                                    #   to eager, but the variable-size repair pass then mostly stays eager)
    cd_graph_min=2                  #   (unpadded sizes) uses of a batch size before it is recorded
    cd_graph_check=25               #   self-check (graph vs eager logits, same inputs) on the first call of every new graph set and then every N calls
    cd_graph_tol=0.1                #   self-check tolerance: max |logit difference| / max |logit|; above it (or < 95% same top byte) graphs are switched off
    cd_graph_rows=512               #   graphs are recorded for at most this many rows; larger batches run as several replays of the same graphs
                                    #   (graph memory ~ proportional to rows: 512 keeps it near a quarter of a 2048-row graph)
    cd_graph_max_rec=800            #   safety: more recordings than this in a run means graphs are being rebuilt too often -> eager
    cd_graph_free_gb=6.0            #   MEMORY GUARD: a new graph set is recorded only while at least this much GPU memory is free (else that batch size
                                    #   stays eager); an out-of-memory error anywhere in the graph path switches graphs off and frees their memory
    kf_warm_batches=8               # v9.8: dream batches read at visit start for the live input factors (kf_drop_a)
    kf_drop_a=True                  # v9.8 (g3): with kf_dream >= 1 the old domains' stored INPUT factors are neither collected nor stored; the visit
                                    #   starts from the dream rows' live input factors (one forward pass); gradient factors stored as before
    dstep=False                     # v9.8 cg8 DIRECT LEARNED STEP (pass-1 visits with old domains, real text on): every dstep_every steps the gradient of a
                                    #   HELD-OUT objective J (new domain's held-out text CE + KL to the stored targets on held-out bank rows of the old domains) is
                                    #   taken before and after the update u; along u, J is fitted by a 1-D quadratic (slopes d0 = gJ(0).u, d1 = gJ(1).u) and the
                                    #   best step length s* = -d0 / (d1 - d0) clipped to [0.5, 2] (d0 >= 0: 0.5; no curvature: 2); the visit's lr multiplier is
                                    #   multiplied by s*^dstep_k, kept in [0.25, 4], fresh at every visit (per domain). Local harness (theory test HD vs P):
                                    #   law 1.902 / old 2.197 vs lr x1 2.004 / 2.182 and lr x2 1.928 / 2.203 (above the lr curve)
    dstep_every=10
    dstep_k=0.5
    dstep_rows=4                    #   held-out text rows per check (drawn once per visit from the stream, never trained on)
    dstep_drows=4                   #   held-out bank rows per check (bank rows < dstep_hold are never drawn for training)
    dstep_hold=32
    dstep_pass1=True                #   only visits with the real-text loss on (strict closed loop in pass 2: no real text, multiplier 1)
    cdet_log=False                  # v9.8 cg8 CHANGE-DETECTION LOG (no effect on training): every step the batch-mean top-block representation is compared with
                                    #   its running mean (1 - cosine) and the real-text loss with its running mean; at each visit end: the switch step's
                                    #   jump vs the visit's own steps (z-score, share of steps at or above it) for both signals
    samp_graph=False                # v9.8 cg8 CUDA GRAPH for the recurrent bank sampler: after samp_graph_warm eager bytes every byte step (embedding, blocks with
    samp_graph_warm=64              #   the windowed state written in place at a device-side slot index, heads) is one graph replay; sampling stays eager (same
                                    #   generator, same draws); self-check against the eager step on cloned state at the first bytes of every call
    cd_slot=False                   # v9.8 cg5 SLOT MEMORY for generation: each segment's factored memory sits in a FIXED-SIZE buffer (trace factors + one slot per
                                    #   generated byte, each slot with its own decay offset), written IN PLACE (the eager path rescaled and concatenated every row's
                                    #   whole memory at every byte, and the cg4 graphs copied it in, cloned and concatenated it again); with cd_graph: graphs per
                                    #   (row chunk, byte position) bound to one persistent full-size buffer: no state copies, clones or concatenations at all
    cd_slot_check=0                 #   TEST: the first N generation calls also run the old path on the same inputs and report the largest log-probability difference
    cd_graph_check2=250             #   self-check interval after the first 40 self-checks (cd_graph_check before that)
    cd_sync_find=-1                 #   >= 0: at this conduit call, report every operation that makes the CPU wait for the GPU (code line and count)
    cd_graph_fake=False             #   TEST ONLY (CPU): the graph plumbing (static buffers, padding, state passing) with the forward re-run instead of replayed
    cd_nosync=False                 # v9d: sync-free conduit bookkeeping (gate calibration, statistics, slicing) - same decisions, fewer CPU-GPU syncs
    cd_mis32=False                  # v9c: exactness-check Grams in fp32 (TF32 off) + fp64 combination, not whole traces cast to fp64
    cd_gen_chunk1=0                 # v9c: > 0: generation chunk (pieces) for domains on ONE try (cd_fok_1try reached)
    cd_prof=False                   # v9: profile of a conduit GENERATION step at the conduit calls in cd_prof_calls (first generation step from there)
    cd_prof_calls=(50,1650)         #   (50: the first pass-2 domain; 1650: the 5th, typically high exactness - single try, confidence gate on)
    rs_sel=False                    # v8 SELECTIVE REPLAY TRAINING: of the recon_rows (pass 1) / cd_recon_rows (conduit) replay-training pieces, a rs_frac
    rs_frac=0.5                     #   share is sampled from a pool rs_pool x larger in proportion to p(1 - p), p = exp(-L x the live model's
    rs_pool=4                       #   teacher-forced replay loss per byte) (scored without gradient: the BORDERLINE pieces), the rest at random
                                    #   the replays are verified copies of the text, so the model keeps practising replay without the real bytes
    self_prot_w=0.0                 # cg15b: SELF-PROTECTION ON REVISITS - the revisited slot's own dream bank joins the protected set, its share x this
                                    #   (cg14e2: Github misrouted to StackExchange's slot left StackExchange with NO dream protection, +0.016 forgetting)
    self_dream_nreal=False          # in a pass with real_w_pass 0 the visited domain is protected by its own stored dreams as well
    cd_par=False                    # conduit: all tries of all rows generated as ONE batch (GPU: one model call per byte instead of one per byte per try)
    cd_eps_floor=1e-9               # exactness tolerance floor (GPU batch-size-dependent numerics: 1e-4; a single wrong byte gives ~1e-2)
    cd_inexact_w=0.25               # conduit weight of an INEXACT replay row (exact rows 1; 0 = learn from exact replays only)
    cd_teacher='frozen'             # 'live': NO TEACHER COPY - the live model encodes, replays, checks and makes the targets in every step | 'domain': PER-DOMAIN TEACHER - a visit's conduit teacher is the model saved at the END OF THAT SLOT'S LAST VISIT
                                    #   (fixed within the visit, so traces stay readable; fresh about its own domain, before later visits overwrote it)
    cd_fixed=False                  # conduit teacher FIXED for the whole no-real-text phase: the weights at its first conduit step (= end of the last
                                    #   real-text pass; the harness 'hippocampus'), instead of each visit's start (whose replay skill erodes)
    recon_diag=False                # at the run end: REPLAY FIDELITY per domain - held-out BPC of a window read starting from ITS OWN snapshot vs from none
    ctx_jump=0                      #   >0: every ctx_jump segments all lanes jump to fresh random places (memory reset): episodes of ctx_jump segments,
    ctx_jump_keep=False             #   True: the memory is NOT reset at a jump - each episode starts from the memory of another document of the same
    slot_mem=False                  # MEDIUM-TIMESCALE MEMORY PER SLOT: every slot d keeps a persistent delta-rule state S_d per block; its real rows start
    slot_mem_gamma=0.98
    dream_pair_full=False           # WRITE-PATH TRAINING (with dream_pair > 0 for the 2 x length bank): every dream row is a WHOLE 2 x seq_len dream
    dream_pair=0.0                  # PAIRED-DREAM EPISODES (learning to use carried memory): the bank holds 2 x seq_len dreams with stored targets from the
    eval_ctx=0                      # evaluation windows of (1 + eval_ctx) x seq_len bytes, scored on the last seq_len bytes only (long-context reading)
    guard=False                     # EARLY DRIFT GUARD (needs bank_hold >= guard_rows): in the first guard_span of a visit, every guard_every (fractions of
    stream=False                    # NO VISIT BOUNDARIES (implies infer_ctx): one byte stream; the model is never told where a domain ends. It watches its
    ema_tail=0.0                    # >0: TAIL AVERAGING - an exponential moving average of all weights (private rows included) with horizon
    ema_adapt=0                     # 19 Dec kra151 ADAPTIVE TAIL (needs ema_tail > 0): the averaging horizon follows the time since the last
                                    #   context change (visit start, or a switch the key detector flags: the average restarts at the current
                                    #   weights). 1 = grow from ema_adapt_min to the cap (ema_tail x visit) over ema_adapt_span of the visit
                                    #   (plastic first); 2 = shrink from the cap to ema_adapt_min (protective first, plastic once settled)
    ema_adapt_min=8.0
    ema_adapt_span=0.5
    ema_adapt_dlo=0.5               #   ema_adapt 3 (needs inf_hjepa and hj_detect): horizon from the cap (surprise >= dhi) down to
    ema_adapt_dhi=3.0               #   ema_adapt_min (surprise <= dlo); inf_hjepa 3 = the key observed only (FiLM keeps the label)
    ema_adapt_size=0                # 19 Dec kra152 SWITCH-SIZED PROTECTION (ema_adapt 1/2; needs inf_hjepa and hj_detect): the span of the
                                    #   schedule scales with the size of the context change the key measured - at a visit start, the mean
                                    #   standardised distance of the first ema_adapt_sn keys from the previous context's reference; at a
                                    #   detected switch, the mean distance over the triggering run. span x clip(size / ref, slo, shi);
                                    #   ref = ema_adapt_sref if > 0, else the mean of the earlier switch sizes (the first switch gets x1)
    ema_adapt_sn=8
    ema_adapt_sref=0.0
    ema_adapt_slo=0.5
    ema_adapt_shi=2.0
    ema_scope='all'                 #   which weights the tail average (and its pull) covers: 'all' | 'mix' (the blocks' sequence-mixing / reading weights only) | 'nomix'
    ngo_lr_mult=1.0                 #   x ngram_lr_mult
    ngram_in_mult=1.0               # learning-rate multiplier of the INPUT-side n-gram tables only (lazy optimiser), e.g. 0.1 = slow input features
    gn_diag=0                       # >0: GRADIENT-NOISE DIAGNOSTIC every gn_diag steps: per-row (window) gradients of the real-text loss on the current batch
    varpro_k=0                      # >0: VARIABLE PROJECTION (head first): before the loss, the current head is refit on this batch's (detached) features;
    varpro_mode='adam'              #   the trunk gradient is then taken at the refit head (envelope theorem). 'adam': varpro_k head-only Adam steps (lr x varpro_lr);
    varpro_lr=1.0                   #   'gn': varpro_k Gauss-Newton steps dW = varpro_lr (C + lam I)^-1 H'(Y - P)/n, C = running mean of H'H/n (online natural
    varpro_lam=1e-2                 #   gradient for the head, prior from all earlier batches), lam relative to mean diag C
    varpro_beta=0.95                #   running-covariance EMA factor of the 'gn' refit (per domain, kept across visits)
    profile_visit=0                 # >0 (GPU): torch.profiler over steps 100-110 of this visit (1 = the first domain); prints the top operations by GPU
    whiten_bf16=False               # True (GPU): the Fisher whitening products around Muon's Newton-Schulz in bf16 (tensor cores) - ~0.6% change of the step
    muon_batch=False                # True: Muon's Newton-Schulz for all same-shape trunk matrices in ONE batched call per shape (same arithmetic, ~29 small
    varpro_batch=False              #   True: the refits solve (C + lam I) X = H'(P - Y) / n directly (LU), all old heads of a step in ONE batched call
    varpro_inv_every=1              #   the refits' inverse (C + lam I)^-1 recomputed every this many uses per head (cached in between: GPU time)
    varpro_old=False                # VARPRO FOR EVERY HEAD: each OLD head also gets one 'gn' refit per step on its own dream rows towards their stored
    head_center=False               # SOFTMAX SHIFT SYMMETRY: after every step each head's rows (and bias) are centred (adding a vector to every row
    muon=False                      # MUON for the trunk: every 2-D weight in the blocks gets orthogonalised Nesterov momentum (5 Newton-Schulz steps),
    muon_lr=1.0                     #   update RMS matched to Adam (0.2 sqrt(max(m,n)); Moonshot 2025) at lr x muon_lr; Adam for everything else.
                                    #   itself, rescaled to Muon's size (no Newton-Schulz orthogonalisation); the per-domain private units (pu_*) and
                                    #   FiLM matrices keep Muon. Local d128: with private units 2.006 -> 1.960 law at the same near-zero forgetting
    muon_ns_steps=5                 # cg12a: Newton-Schulz iterations per Muon step (5 = standard; 3 = cheaper, weak directions amplified ~41x instead of ~490x)
    muon_mom=0.95                   #   Zero rows / columns of a gradient stay zero (private / reserve units keep their isolation).
    dec_prot=0.0                    # >0: DECOUPLED PROTECTION (AdamW-style): the dream-KL gradient of the trunk's 2-D weights is taken OUT of the Muon
    dec_mode='move'                 #   normalisation and applied as a plain step lr x muon_lr x dec_prot x 0.2 g / rms_long(g) (per-matrix scalar RMS over ~100
    pmuon=False                     # PROTECTED MUON (use with muon): real-text KRONECKER FISHER memory. Every kf_every steps one extra forward/backward on the
    kf_every=10
    kf_lam=1.0
    kf_kalman=0.0                   # >0: KALMAN-CONSISTENT strength: the whitening's lam becomes kf_lam x kf_kalman / (visits the OTHER domains have contributed),
    kf_kalman_max=0                 #   >0: the visit count is capped here (discounted Kalman: precision saturates instead of freezing the trunk on long runs)
    probe_visits=()                 # DREAM-SOURCE PROBE (diagnostic, training unchanged): at these visits, before and after training, each old domain's real-text
    sleep_eps=0.0                   # >0: CLOSED-LOOP DREAMING (sleep pressure): each old domain d has a pressure p_d (init 1, kept across visits) multiplying
    sleep_eta=0.02                  #   its dream-KL weight; after every dream step p_d <- clip(p_d exp(sleep_eta (KL_d / sleep_eps - 1)), sleep_pmin, sleep_pmax)
    sleep_pmin=0.25                 #   with KL_d the domain's own dream KL this step (dual ascent on the budget KL_d <= sleep_eps nats/byte): protection binds
    sleep_pmax=8.0                  #   only where a domain actually drifts; fragile domains get more, stable ones less
    sleep_rel=0.0                   #   >0: RELATIVE budgets instead: domain d's budget = sleep_rel x its own reference KL (mean of its first 20 dream measurements
    bank_keep=0                     # with bank_roll: the first bank_keep rows of every bank are never re-dreamed (a small persistent ANCHOR with the domain's
    dctl=''                         # DRIFT-BUDGET DREAM CONTROLLER (bank-free closed loop; replaces sleep pressure): dream RATE r (weight fixed at 1, the
    dctl_rel=1.5
    dctl_rmin=0.125                 #   lowest dream rate (1 in 8 steps)
    dctl_calwin=0.0                 #   >0: PER-VISIT CALIBRATION - dream every step for the first dctl_calwin of each visit; each domain's allowance is then
    sleep_ref_frac=0.0              #   >0: the relative budget's reference = the first sleep_ref_frac x steps_per_task dream measurements (default: 20).
    sleep_kmax=1                    #   >1: ADAPTIVE DREAM RATE - dream only every sleep_kmax steps (weight x k) while every domain's smoothed KL is under its
    pu_k_base=0                     # >0 (with pu_k > pu_k_base): SURPRISE-TRIGGERED GROWTH (neurogenesis): every domain starts with pu_k_base private units;
    kf_sketch_tok=4096              #   rows of each collected batch used for the sketch (strided subsample; 200 collections per visit)
    bank_roll=0.0                   # >0: ROLLING DREAM REFRESH: at every visit end, bank_roll of every OTHER old domain's bank rows (oldest first, cyclic) are
    ema_pull_rel=0.0                #   >0: the pull scaled to the averaging window instead: per step 1 / (ema_pull_rel x horizon), horizon = ema_tail x visit
    kf_maxdim=4096                  #   factors larger than this are kept diagonal (memory)
    kf_source='sample'              #   'sample': extra forward/backward with model-sampled labels (true Fisher); 'main': the factors come FREE from the
    cd_reuse_k=0                    # >0: SPACED REPLAY REUSE (same domain), see cd_reuse_mode
    cd_reuse_lag=15
    cd_reuse_mode='uniform'         #   'uniform' | 'mix' (half by fragility, half uniform) | 'upw' (fragile pieces x cd_reuse_upw) | 'loop' (maintenance loop)
    cd_gate_mode='surprise'         # with cd_gate_keep: 'surprise' (most surprising pieces) | 'kpp' (DIVERSITY: k-means++ / BADGE-style sampling on each
                                    #   piece's teaching-gradient embedding sum(p_student - p_target), origin as first centre so tiny-signal pieces are rarely
                                    #   chosen) | 'rand' (random control)
    dream_sim=''                    # SIMILARITY-WEIGHTED DREAMS (SWIL, McClelland et al. 2020): within each old domain, the dream row is picked among
                                    #   dream_sim_k candidates by a RANK-1 (LoRA-like) gradient signature at the head input, (mean z, mean dz) per row, against
                                    #   the current learning's signature: 'harm' = predicted loss increase under the current step; 'abs' = |similarity|
    dream_sim_k=4
    cd_store_cap=0                  # >0: BOUNDED LONG-TERM STORE (hippocampus): windows admitted by REDUCIBLE SIGNAL (+ random share), kept ACROSS visits,
                                    #   re-checked on a spaced schedule (any domain, its own head), retired once consolidated, capped (evict the most consolidated)
    cd_store_adm=0.25               #   share of each call's rows admitted by the highest positive reducible signal
    cd_store_rand=0.0625            #   + each row admitted at random with this probability (~20% of admissions: frequency)
    cd_store_k=8                    #   stored windows re-checked (and re-taught) per conduit step
    cd_store_retire=0.25            #   retire when the window's remaining signal (positive part, per piece) has fallen to this share of its value at admission
    cd_store_admit='rho'            #   'rho' (reducible signal) | 'rand' (control: the same number admitted at random)
    inf_on=False                    # cg20 OFFLINE INFERENCE IN SLEEP: probes planted in the text, a sentence store (real text in real passes, VERIFIED
    inf_probes=150                  #   bytes only in closed-loop passes), bridge-centred chaining after every visit, conclusions consolidated (see inf_sleep)
    inf_hops3=0.33                  #   share of three-hop probe chains
    inf_plant_k=6                   #   copies of each probe fact sentence per pass in its domain's text
    inf_probe_file=''               #   optional JSONL from the API probe script (natural-language chains); default: templated chains, invented names
    inf_store_cap=200000            #   sentences kept (only sentences with >= 2 candidate names)
    inf_df=40                       #   a name is 'rare' (bridge / partner) if seen in at most this many windows
    inf_maxfan=6                    #   ABSTAIN: a bridge with more partners than this is a hub and gives no conclusions
    inf_budget=600                  #   conclusions per sleep
    inf_steps=60                    #   consolidation steps per sleep (conclusions planted alone into kept verified windows)
    inf_rows=16                     #   rows per step
    inf_rowlen=256                  #   bytes per consolidation row (conclusions need little context; 4x cheaper than full windows)
    inf_lr=0.1                      #   lr multiplier
    inf_target=30                   #   a conclusion is rehearsed until it has been in this many consolidation rows
    inf_mix=0.5                     #   share of conclusion rows (the rest: anchor windows, interleaving)
    inf_anchor_w=1.0                #   weight of the anchors' KL to the frozen pre-sleep model
    inf_eval_every=1                #   probe recall from the weights every this many visits (0: only at the end)
    inf_cons='w'                    #   cg20h: 'w' consolidate into the weights (Adam, KL anchors) | 'mem' into a FAST STORE: sparse error-memory corrector on the pre-head features
    inf_mem_dx=4096                 #   fast store: expansion units
    inf_mem_act=0.02                #   fast store: share of units active per position
    inf_mem_beta=0.5                #   fast store: delta-rule write strength
    inf_mem_gain=1.0                #   fast store: logit gain of the correction
    inf_mem_nofill=0.5              #   fast store: share of conclusion rows written with no context before them
    inf_name_mem=1                  # 10 Nov NAME MEMORY (inference.namemem; on by default): one entry per fact beside the weights, two-part key
                                    #   (subject name + answer slot), SERAC-style slot gate with re-anchoring; acts only in the store-on probe evaluation and its readouts
    inf_nm_max=384                  #   name memory: most entries (newest conclusions up to half, then newest recorded facts)
    inf_nm_selfc=1.0                #   name memory: self-contrast weight when fitting values
    inf_nm_min_seen=2               #   name memory: a recorded fact must have been seen in at least this many sentences (most seen first)
    inf_nm_assoc=0.0                #   1 Dec kra67: >0 = a name-memory / question-pool fact must be seen together >= this x the chance count df(A) df(B) / windows read
    inf_nm_trace=0                  #   1 Dec kra67b READOUT: where each planted probe fact drops out of the name memory (not recorded / name or relation rejected / too few sightings / association / outranked at the cap)
    inf_nm_pairseen=0               #   1 Dec kra67d: rank name-memory facts by the sightings of the name PAIR over every relation phrase linking them (a planted fact read in several wordings split its count)
    inf_nm_rank_oe=0                #   2 Dec kra68: 1 = name-memory facts ranked by sightings / (c + chance sightings from the names window counts), c = median chance level of all candidates
    inf_nm_min_entries=32           #   name memory: stays off until it holds this many facts (its slot gate needs material)
    inf_nm_value='hidden'           #   name memory: 'hidden' (default) = a fitted change to the edited layer's output; 'logit' = the stored answer
                                    #   byte raised to beat the best other byte by inf_nm_margin nats, nothing fitted (local full run, 10 Nov: recall
                                    #   as good or better, but misfires cost 3-4x more on a full memory; staleness is mostly the keys, in both)
    inf_nm_margin=1.0               #   name memory, logit value: margin in nats
    inf_carry=0.0                   # 10 Nov CARRY THE SUBJECT (inference.carry; off): weight of an auxiliary loss teaching the trunk to keep the latest name
                                    #   readable at the bytes after it (InfoNCE among the batch's names, at the edited layer's input)
    inf_carry_dist=32               #   carry: bytes after a name that are trained
    inf_carry_n=128                 #   carry: sampled bytes per batch
    inf_carry_tau=0.1               #   carry: InfoNCE temperature
    inf_carry_dim=128               #   carry: projection size
    inf_carry_every=1               #   carry: apply the loss every this many training steps
    inf_distill=0                   # 10 Nov DISTILLATION IN SLEEP (inference.distill; off): the name memory's facts taught to the trunk's blocks each sleep in
                                    #   self-written wordings (never a test wording), anchors on stored sentences, a brake with rollback
    inf_distill_steps=40            #   distillation: steps per sleep
    inf_distill_rows=16             #   distillation: questions per step
    inf_distill_lr=0.01             #   distillation: learning rate as a multiple of lr (first dose; then a third, a ninth if over the brake; GPU 10 Nov: x0.03 cost +0.098 BPC)
    inf_distill_merge=0             #   9 Dec kra94 (needs inf_distill): FAST COPY + WEIGHT MERGE - train once at the full dose, then move the trunk a share a
                                    #     (1, 1/2 ... 1/16) of the way to the copy; the largest share within the brake is kept ([DISTILLATION, WEIGHT MERGE])
    inf_distill_anchor=1.0          #   distillation: weight of the anchor KL on stored sentences
    inf_distill_arows=16            #   distillation: anchor rows per step
    inf_distill_wake=0.25           # 10 Nov INTERLEAVED DISTILLATION (on by default from 11 Nov; 0 = off): weight of a few question rows about stored facts added to every real-text
                                    #   training step (same backward and optimiser: Fisher whitening, real-text loss and dream rows apply; no burst)
    inf_distill_wake_rows=4         #   interleaved distillation: question rows per training step
    inf_distill_wake_aklrows=0      #   17 Nov: anchor rows per step (0 = inf_distill_wake_rows)
    inf_distill_wake_aklall=0       #   17 Nov: 1 = the soft anchor over EVERY old slot each step (replay across domains), not one random slot
    inf_distill_wake_aklcache=32    #   17 Nov: stored real sentences per slot in the anchor cache
    inf_distill_wake_aklslot=-1     #   17 Nov: the slot (domain) the taught facts compete with (Wikipedia = 1), weighted by inf_distill_wake_aklfw in the anchor
    inf_distill_wake_aklfw=1.0
    inf_distill_wake_decay=1.0      #   17 Nov: the question rows' weight x decay^(visit - inf_distill_wake_decay_from) in later visits
    inf_distill_wake_decay_from=2
    inf_distill_wake_decay_min=0.0  #   18 Nov: FLOOR on that decay (0 = none). GPU kcr2: facts recalled 0.81 at visits 4-5 -> 0.67 at visit 7, when the decay reaches 1/32-1/64; 0.125 keeps visits 1-5 as kcs
    inf_distill_wake_concboost=0    #   17 Nov (queue 49): 1 = conclusion rows (not facts, not refusals) sampled x 1/(the decay at this visit); the budget unchanged
    inf_distill_wake_params='mlp_out' #   11 Nov: 'mlp_out' = only the blocks' mlp_out weights take the question gradient ('' = every parameter)
    inf_distill_wake_proj=0         #   11 Nov: 1 = ANCHOR PROJECTION (A-GEM): the question gradient's component that would raise next-byte loss on
                                    #   stored real sentences (inf_distill_wake_rows of one slot per step) is removed
    inf_distill_readonly=0          #   11 Nov CONTROL: 1 = the question pool, the never-taught split and every distillation readout as usual, but no question rows trained
    inf_distill_pool_max=2000       #   11 Nov CAPACITY: >0 = the question pool takes up to this many facts and conclusions from the store (0 = the name memory's material, cap inf_nm_max)
    inf_distill_conc22=1            #   11 Nov READOUT: conclusions taught vs never taught x closed-form edits in place vs subtracted (+ never taught with both premises taught)
    inf_distill_ever=256            #   11 Nov READOUT: recall over a stable sample of every fact EVER taught (and control ever held), by still/left the pool and age
    inf_distill_wake_ondream=0      #   11 Nov: 1 = question rows only on steps that also train on dream rows, weight x the dream interval (same dose)
    inf_distill_wake_akl_fix=0      #   9 Dec kra95 FIXED ANCHOR: the soft anchor's targets per slot frozen at the first sleep that caches the slot (not refreshed
                                    #     each sleep): drift measured against a fixed early model, after O'Neill 2026 (KL to the original model)
    inf_distill_wake_akl=0.0        #   11 Nov: >0 = SOFT ANCHOR: + this x KL(the model at the last sleep || now) on stored real sentences of old slots
    inf_distill_repair=0            #   11 Nov: >0 = REPAIR REPLAY at each sleep: this many steps of that KL on the old slots (previous sleep's predictions)
    inf_distill_repair_lr=0.1       #     its Adam lr = cfg.lr x this
    inf_distill_wake_spaced=0       #   11 Nov: 1 = SPACED REHEARSAL: facts answered in a taught wording at a sleep sampled 1/interval (doubling to 16)
    inf_distill_opalg=0             # 11 Nov READOUT: OPERATOR ALGEBRA on the rule world - relation operators on the trunk's name codes compose? discover the rules (vs a shuffled null)?
    inf_distill_relmod=0            # 11 Nov READOUT (step 3): RELATIONAL MODULE - N training steps of free name codes + relation operators on the reader's facts; rules vs a shuffled null, proposed composite facts scored (nothing written)
    inf_rm_hubguard=0               # 1 Dec kra67: the relational module never merges a HUB relation (one that matches two relations that do not match each other; kra66-B GPU merged child-of and supervised-by into '>')
    inf_rm_maxrel=24                # 1 Dec kra67b: the relational module keeps this many relations (largest first; kra66-B / kra67a GPU hit 24 with byte names and learned no rules)
    inf_distill_relmod_write=0      # 11 Nov STEP 4 (ONE MODEL CHANGE): 1 = the relational module's written facts (rule verified 0.9+, stored premises) join the question pool; a fifth held back
    inf_reader_chunk=0              # 11 Nov FAST SEQUENCE CHANNEL READER: 1 = online counts of the text read; frames = common word sequences, fillers = what varies;
                                    #   (filler, frame, filler) records into a SEPARATE evidence record S_['relc'] (readouts: [READER vs GOLD], relational module on real text)
    inf_reader_chunk_k=300          #   the K most frequent word types are frame material
    inf_reader_chunk_skip=3         #   records between fillers up to this many apart
    inf_reader_chunk_gap=12         #   frames up to this many tokens
    inf_reader_chunk_cap=1000000    #   bound on each count table and on the record's keys
    inf_reader_gold=1               # 11 Nov READOUT (with inf_bench): the evidence record(s) scored against the benchmark's gold relations each sleep
    inf_rw_nosleep=0                # 12 Nov: 1 = the sleep layer never concludes the rule world's two-hop pairs (held out like inf_kgx_hold): composites reach the trunk only via step 4
    inf_distill_relmod_write_ctl=0.0  # 12 Nov POWERED STEP 4: > 0 = this share of the relational module's written facts held back (own hash) instead of the general fifth
    inf_distill_relmod_ctl_tail=0   #   18 Nov: 1 = the held-back share is drawn BY ANSWER (relation, C): every composite with the same answer (a family's grandchildren) is held back together, so none can be answered from a taught sibling
    inf_rule_world_premk=1          #   21 Nov kra25 (MODEL CHANGE when > 1): rule-world premises (child of / supervised by) planted this many times as often
    inf_rule_world_chainplant=0     #   21 Nov kra23 ROUTE B (MODEL CHANGE when 1): planted rule-world composites written with their bridge, 'X is a grandchild of M > Z.' 2 (kra26): both steps spelled, 'X is a grandchild of: X is a child of M; M is a child of Z.' 3 (kra27): step 1 without the subject restated
    inf_rule_world_align=0.0        #   22 Nov kra30 (MODEL CHANGE when > 0): JEPA step-2 alignment on planted arrow chains, in the question-row step (distill.distill_wake_loss)
    inf_distill_gate_min=0.0        #   22 Nov: a floor on the gate's calibrated threshold (the visit-1 calibration gave 0.12-0.13 -> never-read 0.40-0.51 at visit 2)
    inf_jd_reg='sigreg'             #   22 Nov: the LeJEPA dream selector's regulariser - 'sigreg' (as before) or 'svreg' (variance floor on random projections)
    inf_rchain=0                    #   22 Nov (MODEL CHANGE when 1) REAL-TEXT CHAINS (inference/realchain.py): containment chains from the distant records; premises of all
                                    #     chains taught as question rows in inf_rchain_frames wordings, train chains in the arrow form 'A in B > C.'; readout on chains
                                    #     whose bridge was never in a taught chain [REAL-TEXT CHAINS, THE TRUNK'S OWN]
    inf_rchain_loc=1                #     bridge and end must be places (automatic type LOC): 'in' also catches dates ('Paris in 1771'); 2 (8 Dec kra90c) = LABEL-FREE: no gold types, the end must itself be read as contained in something
    inf_rchain_arrowprem=0          #     22 Nov: each real-text premise also taught this many times as 'B > C.'
    inf_rchain_crel=''              #     22 Nov: the composite's own relation ('is within'); empty = 'in', the same prompt as first premises worded 'in' (kra32: test heads never chain)
    inf_rchain_oracle=''            #     only records whose pair carries one of these gold relations (e.g. 'P131,P17,P30,P361'; an oracle reader); empty = the reader as is
    inf_rchain_ntr=400              #     taught chains (at most)
    inf_rchain_test=150             #     test chains (at most)
    inf_rchain_testq=0.3            #     share of bridges held out
    inf_rchain_frames=2             #     premise wordings (1-3)
    inf_rchain_rows=8               #     rows a question-row step (half premises, half chains)
    inf_rchain_w=1.0                #     weight of their loss
    inf_rchain_align_step=2         #     3 = align step 1 too ('A is within ' ~ 'A <w1> ')
    inf_rchain_align=0.0            #     JEPA step-2 alignment weight ('A in B > ' ~ 'B <w2> ')
    inf_align_mode='cos'            #     22 Nov: JEPA step-2 alignment loss for the rule world and real-text chains: cos | nce (contrastive, best in synthetic) | res (centred)
    inf_rchain_paraw=0              #     22 Nov kra38: real-text premises also taught in N paraphrased containment wordings ('A is located in B.', ...; never the composite's)
    inf_rchain_s1frame=0            #     22 Nov kra41: first real-text premises also taught in the chain's step-1 context, 'A is within ' -> 'B >' (N copies)
    inf_rule_world_align_step=2     #   22 Nov kra31: 3 = align STEP 1 too ('A r2 ' ~ 'A r1 '); synthetic, one wording: 0.15-0.19 -> 0.50-0.68
    inf_rule_world_premarrow=0      #   22 Nov (MODEL CHANGE when > 0): each rule-world premise also planted this many times as 'M > Z.' (the chain's step-2 context)
    inf_rule_world_premw=0          #   21 Nov kra28 (MODEL CHANGE when > 1): rule-world premises planted in this many wordings (knowledge augmentation; probes._RW_PREMW)
    inf_rule_world_pure=0.0         #   18 Nov: share of rule-world families / charts with NO composite planted (pure test families; readout RELATIONAL MODULE WRITES, PURE FAMILIES)
    inf_rule_world=12               # 11 Nov RULE WORLD (on): N families and N org charts whose facts obey composition rules (grandchild = child o child, skip level = supervisor o supervisor), half the composite facts held out
    inf_rollout=0                   #   19 Dec kra153 ROLLOUT ROUTE (evaluated each sleep, nothing written): one-hop predictor over the trunk's name codes, two hops by
                                    #     rollout with snapping to each relation's recorded answers, answering only above inf_rollout_gate (N = training steps)
    inf_rollout_gate=0.25
    inf_rollout_max=0               #   19 Dec kra154: train P for at least inf_rollout steps, then until the loss EMA < inf_rollout_stop, at most this many
    inf_rollout_stop=0.0
    inf_rollout_narrow_train=0      #   kra154: train P over each relation's recorded answers (as the test), not all names
    inf_rollout_margin=0.0          #   kra154: also require the first hop's margin over the runner-up
    inf_rollout_subj=0              #   19 Dec kra155: answer only when each hop starts from a name recorded as a subject of that relation (never-read names abstain)
    inf_rollout_ctx=0               #   19 Dec kra157 GENERALISATION DIAGNOSTIC (readout only, with inf_rollout): >0 = up to this many read sentences per name build
                                    #     READING CODES (trunk states at the name, and after it) beside the name code; one-hop taught / held back for an MLP and a
                                    #     ROTATION operator (shared projection + one angle per pair of dimensions per relation), with a shuffled-context control
    inf_rollout_ctx_rotx=1.0        #   kra157b: rotation operator step cap x this (and lr x3 when > 1); visit 3-4 runs hit the cap with loss 0.35-0.74
    inf_rollout_ctx_2hop=0          #   kra157b: TWO HOPS over the reading codes (A -> B snapped -> C), chains split by premises taught / only read
    inf_rollout_gkey=0              #   20 Dec kra158 GENERIC KEY + FAST WEIGHTS (readout, with inf_rollout_ctx): key = the trunk's state at the name (aligned), sparse
                                    #     random expansion (pattern separation), delta-rule fast-weight writes of what was read after it; FAST code, OPEN candidates
                                    #     (no recorded-answer list), familiarity = size of the read (replaces the subject check's lookup)
    inf_rollout_gkey_D=4096         #     expanded key size
    inf_rollout_gkey_k=32           #     active units per key
    inf_rollout_gkey_beta=0.5       #     delta-rule write rate (synthetic check: 1.0 recall 0.62, never-read open 0.33; 0.5: 0.93, 0.05)
    inf_rollout_gkey_centre=1     #   kra158b: remove the codes' shared direction before keying (else every name hits the same sparse rows)
    inf_rollout_gkey_sweep=''      #   kra158c: extra write rates to compare, e.g. '0.1,0.02,0' (0 = Hebbian sum); readout only
    inf_rollout_gkey_dump=''       #   kra158d: path prefix; saves the generic-key readout inputs per visit for offline work (local only)
    inf_rollout_gkey_attn=1        #   kra158e: EPISODIC read: keep every mention (learned key, whitened value) and read by attention over the keys (offline: right
                                   #     name first 0.91, read-only one-hop 0.56 vs 0.39 name-string average, TH 0.49 vs 0.09); 0 = the compressed matrix
    inf_rollout_gkey_tau=0.02      #     attention temperature
    inf_rollout_gkey_vf=1.0        #     kra160: whitening keeps the principal directions carrying this share of the variance (1.0 = all, as tested locally)
    inf_rollout_gkey_vfsweep=''    #     kra160: extra shares to report (answers and familiarity per setting), e.g. '0.99,0.95'
    inf_rollout_gkey_dump_all=0    #     with inf_rollout_gkey_dump: also save every position's state, byte and surprise for this many read sentences (offline write tests)
    inf_epi=0                      #   20 Dec kra159 EPISODIC MEMORY IN THE FORWARD PASS (readout, with inf_rollout_ctx): episodes at write positions of stored
                                   #     sentences (key = window state + learned key map, value = what follows, second key = the window re-read alone);
                                   #     a question reads through its rarest familiar window; an adapter adds the read to the trunk; open recall, no name list
    inf_epi_n=30000                #     most recent stored sentences written
    inf_epi_win=6                  #     window bytes for keys
    inf_epi_write='wordend'        #     write positions: 'wordend' (before a space or punctuation byte), 'units' (ends of the byte-name reader's
                                   #     learned MDL units: no space rule), 'learned' (before its learned separators), 'names' (the reader's name spans) or 'all'
    inf_epi_modes=''               #     several write modes reported side by side, e.g. 'wordend,units,learned' (default: inf_epi_write)
    inf_epi_cmax=64                #     a window seen more often than this is common (not a query; not a key-map positive)
    inf_epi_tau=0.02               #     attention temperature
    inf_epi_fam=0.95               #     familiarity: cosine of re-read windows
    inf_epi_vf=1.0                 #     whitening: share of variance kept
    inf_epi_steps=600              #     key-map InfoNCE steps
    inf_epi_fit=800                #     adapter steps on taught facts
    inf_epi_hid=256                #     kra159b: adapter hidden width (0 = linear)
    inf_epi_keep=1.0               #     kra159c: weight of keep rows (stored sentences: the read must not change the prediction)
    inf_epi_unk=1.0                #     kra159d: an unknown span makes the memory abstain only if the trunk's surprise at it reaches this (nats per byte)
    inf_distill_read_recall=0.0    #   kra162 STEP 2: share of open-book rows whose source is what the generic memory RECALLS for the question
                                   #     (the stored sentence its read attends to most; none where it abstains) - the trunk learns to answer from its own recall
    inf_distill_read_recall_check=0  #   kra163e CHECKED RECALL: 1 = the recall is a row's source only when it holds the answer; otherwise (and where the
                                   #     memory abstains) the row keeps its own stored source (0: recall always, abstain = closed-book)
    inf_distill_read_recall_on=0   #     keep the memory built in the sleep readout for the next wake (needed by inf_distill_read_recall)
    inf_epi_persist_mode='names'   #     which write gate's memory is kept
    inf_epi_query_from_span=0      # kra163j: the memory's contextual query re-read from the chosen name onwards (a frame before the name no longer
                                   #   changes the query; rd2 name-not-first retrieval 0.37-0.40 vs 0.80)
    inf_epi_pointer=0              # kra163i THE POINTER AS THE MEMORY'S ANSWER PATH: attention from the question over the recalled sentence's bytes
                                   #   picks the answer's start (the reader's name span there); kept across sleeps, retrained each sleep on taught
                                   #   facts whose recall holds the answer (rd1: held back 0.72 end to end vs 0.08 for the trunk decoding)
    inf_epi_pointer_n=800          #     taught facts per fit
    inf_epi_pointer_steps=400      #     steps per fit (warm or new)
    inf_epi_drift_readout=0        # kra163i KEY DRIFT readout: the previous memory's span keys re-read by today's trunk, raw / rotation / ridge linear map
    inf_epi_realign_ridge=0.1      #     ridge of the linear map
    inf_epi_pointer_swap=0.0       # kra165b: + name-swapped copies of the pointer's training items (share of the items; the answer exists only in the context)
    inf_epi_pointer_shortcut=0     # kra165b SHORTCUT TEST readout: pointer answer start found as read vs with the answer / the subject swapped for fresh names
    inf_epi_realign=0              # kra165 LIVE RE-ALIGNMENT of the familiarity gate during the wake: ridge map (top inf_epi_realign_dims whitened directions, inf_epi_realign_n anchors) + cut recalibrated on look-alikes
    inf_epi_realign_dims=256
    inf_epi_realign_n=1500
    inf_epi_realign_every=4000     #     refit after this many queried questions
    inf_epi_realign_recall=0       #   kra165c RECALL RE-ALIGNMENT: the contextual query state mapped to the old trunk's raw space (ridge from the new
                                   #     top inf_epi_realign_dims whitened dims, on the memory's own episodes re-read), refit with the gate
    inf_epi_pointer_self=0.0       # kra165c SELF-MADE POINTER QUESTIONS: + this share (of the taught items) of stored sentences 'A r B.' asked as
                                   #   'A r' -> B (never-taught question states; held-back test names left out)
    inf_epi_pointer_wake=0         # kra165c WAKE POINTER REFRESH: re-fit the pointer on today's trunk states at every re-alignment refit
    inf_epi_pointer_wake_steps=100 #   steps per refresh
    inf_epi_recall_k=1             # kra165c TOP-K RECALL: the pointer reads the k best distinct recalled sentences joined (best last); 1 = the top one
    inf_epi_recall_sep=0           # kra165d SEPARATE READING: the k recalled sentences read one at a time, the pointer's most confident one wins (training: the one holding the answer)
    inf_epi_pointer_negs=0         # kra165e: pointer training with the OTHER recalled sentences as negatives (one softmax over every recalled sentence)
    inf_epi_rt_cloze=0             # kra165e readout: REAL-TEXT CLOZE on held-back Re-DocRED sentences read once (first name -> last name, same wording)
    inf_epi_rt_cloze_n=300
    inf_epi_rt2=0                  # kra165i readout: REAL-TEXT CLOZE STAGE 2 - gold entity mentions as question and answer (every type), SQuAD EM / F1, by type
    inf_epi_rt2_n=400
    inf_epi_retain_floor_max=0.0   # kra165j PAIR CAP: the pair floor only fills spare room - span floor + pairs at most this share of the room (the span floor is never cut by it; 0 = no cap)
    inf_epi_retain_used=0          # kra165j: sentences with verified use are kept before the floors
    inf_epi_fam_null='anagram'     # kra165j: the adaptive familiarity cut's null - 'anagram' (kra165h) or 'splice' (two stored name spans joined: harder, label-free)
    inf_epi_fam_cap=1.0            # kra165j: ceiling on the adaptive familiarity cut (1.0 = none; never below the base cut)
    inf_wf_dream=0                 # kra165j WORD-FREE DREAMS: byte-reader tokens / names in the dream-pair TF-IDF, the JEPA judge's hard negatives and the name-indexed pool (not word runs or capitals)
    inf_epi_rt3=0                  # kra165k readout: REAL-TEXT STAGE 3 - paraphrased gold-relation questions, a BM25 retrieval baseline, how stage-2 answers go wrong
    inf_epi_unk_tok=0              # kra165l: a byte-reader token (4+ bytes) never counted in anything read makes the memory abstain, as an unknown name span does (2 = measure only)
    inf_epi_recall_lex=0.0         # kra165m HYBRID RECALL: weight of BM25 over byte-reader tokens (scaled to the question's best = 1) in the recall re-rank, its best sentences added as candidates
    inf_epi_recall_lex_m=8
    inf_epi_ans_join=0             # kra165m WHOLE-NAME ANSWERS: the pointer's name span joined with the following ones across the byte reader's inner separator
    inf_epi_ptr_nstart=0           # kra165n NAME-START POINTER: the pointer chooses only among positions where the byte reader's name spans start (training: + the answer's start)
    inf_epi_ans_join_rec=0         # kra165o: the whole-name join goes on only while the longer name occurs as a unit in another stored sentence
    inf_epi_ans_join_rare=0        # kra165p: the join also goes on when the next name span is itself rare (reads within the byte reader's rarity limit)
    inf_epi_ans_learned_sep=0      # kra165p: the pointer's fallback answer ends at the byte reader's learned separators, not at a fixed '.', ',' or ';'
    inf_epi_query_fast=0           # kra165q SPEED: the memory query's per-span values copied to the host once per question (identical values)
    inf_epi_ptr_tokstart=0         # kra165r TOKEN-START POINTER: with inf_epi_ptr_nstart, the pointer may also choose the start of ANY byte-reader token (a name
                                   #   stops being a name once read more than inf_df times: '2018', 'India' - then it could not be pointed at)
    inf_bytes_sep_class=0.0        # kra165r SEPARATOR CLASS TEST: a NEW learned separator mostly (share >= this) inside runs of 3+ bytes of its own learned
                                   #   byte class (classes from the byte before and the byte after; median of 8 class models) is refused - digits in numbers; from the second
                                   #   lexicon refresh (the first sleep unchanged); 0 = off
    inf_bytes_sep_prov=0           # kra165v SHORTLIST AND REASSESS for separators found only by description length: 1 = a NEW one (not found by edge
                                   #   rate, not confirmed before) must be re-found on all three disjoint thirds of the reservoir to be accepted now; found on
                                   #   fewer it is PROVISIONAL (not used) and reassessed at the next refresh (accepted when 2+ of 3 agree); 0 = accepted at once
    inf_bytes_sep_class_v1=0       # kra165v VISIT-1 CLASS TEST: 1 = the separator class test also runs at the FIRST lexicon refresh (no separators learned
                                   #   before: every separator but the commonest counts as new); offline, with none learned before, the description-length
                                   #   separators took digits '0' '1' '2' (five-domain mix) and '0' '1' 'A' 'R' '_' '}' (ArXiv + PubMed) unrefused; 0 = second refresh on (kra165r)
    inf_epi_realign_pre_hold=0     # kra165r PRECOMPUTE SPEED: the step-2 precompute (every pool question recalled once, the trunk unchanged) keeps one
                                   #   re-alignment fit instead of refitting every inf_epi_realign_every questions (about 8 refits a precompute)
    inf_epi_lattice=0              # kra165t LEARNED START SHORTLIST + END CHOOSER: the pointer chooses among the top inf_epi_lattice_k token starts of a learned
                                   #   start score (with inf_epi_ptr_nstart), the answer ends where a learned end chooser says (1-6 tokens), both trained on
                                   #   swapped self-made items (invented answers put into stored sentences; no gold, no word list); replaces the join rules
    inf_epi_lattice_k=8
    inf_epi_lattice_n=3000
    inf_epi_ptr_align=0            # kra168 QUESTION ALIGNMENT: 1 = the pointer adds a learned term per start position: log(1 + bytes of the question ending right
                                   #   before it in the context) and whether the start repeats the question (byte matching; the trunk lacks precise lookup)
    inf_epi_ptr_align_subj=0       # kra168b SUBJECT ANCHORING: 1 = two more learned alignment features - nearness after the question's own name span in the
                                   #   context and the first name start after it (paraphrased questions: offline nearest name after the subject 0.55 vs 0.16)
    inf_epi_ptr_wide=0             # kra168c WIDER CANDIDATE STARTS: 1 = token starts within 160 bytes after the question's own name span may start the answer
    inf_epi_ptr_joint=0            # kra168 JOINT ANSWER SCORING: 1 = one softmax over every position of every recalled sentence; the top positions' answers
    inf_epi_ptr_joint_k=8          #   with the same string summed; the answer is the most probable string (its probability kept for calibration readouts)
    inf_epi_selfteach=0            # kra166 SELF-TEACHING AND GRADUATION: 1 = each sleep the model quizzes itself on facts it has only read (cloze from a stored
                                   #   sentence's first byte-reader name span to a later one) through its own memory path; answers the memory gets right become
                                   #   practice rows for the next wake (half the facts, by hash, a never-practised control group); a fact the trunk answers alone
                                   #   (store off) inf_epi_selfteach_grad sleeps running graduates (no more rows; releasable, counted); held-back items excluded
    inf_epi_selfteach_n=300        #     new facts quizzed each sleep
    inf_epi_selfteach_cap=900      #     facts tracked across sleeps (the most recent kept)
    inf_epi_selfteach_rows=8       #     practice rows per question-row step
    inf_epi_selfteach_w=0.5        #     their weight
    inf_epi_selfteach_grad=2       #     sleeps running the trunk alone must be right to graduate
    inf_exc_train=0                # kra172 SLEEP EXCITATION (MODEL CHANGE): each sleep, rows from route J's recorded chains go to the next wake - EXCITATION "A r1 B'. A r3 " -> r2(B'),
                                   #   CONTROL the same edit with the premise asked; + the TRUNK-ALONE test on held-out subjects (memory and store off)
    inf_exc_mode='split'           # kra172: 'split' = arms by rule (hash), 'all_e' / 'all_c' = every rule one arm (for a two-run comparison)
    inf_exc_k=4                    # kra172: counterfactual edits per training chain each sleep
    inf_exc_rows=8                 # kra172: rows per wake step
    inf_exc_w=0.5                  # kra172: their weight
    inf_exc_clean=0                # kra172c: 1 = the edited bridges split by hash (rows never use a test bridge) - the clean trunk-alone test
    inf_exc_ctx=0                  # kra172c: 1 = the true premises also trained after another recorded fact (many contexts), as many rows as the excitation rows
    inf_kmc_rulej_hop3=0           # kra173 READOUT: route J's first-hop operator iterated three steps (clean-up to the nearest recorded name between steps vs none)
    inf_gist=0                     # kra173 GIST JEPA (MODEL CHANGE): rank-k latent predictor per relation on the trunk's name codes, noisy input, InfoNCE; the loss reaches the trunk
    inf_gist_k=32                  # kra173: predictor rank (offline: rank 32 + noise 0.83 direct on new people)
    inf_gist_shared=0              # kra184 (MODEL CHANGE): > 0 = ONE shared basis of this rank for every relation, each relation a coefficient vector (offline: 4x faster MDL repayment)
    inf_kp_readout=0               # kra184 READOUT (with inf_premises): known pairs teach wordings on real prose - distant-set facts as the memory stand-in, benchmark records scored against gold
    inf_kp_kmin=5                  # kra184: known pairs a wording needs under one relation
    inf_kp_pur=0.8                 # kra184: share of the wording's known pairs that must be that relation's
    inf_kp_tb=0.5                  # kra184: byte-trigram Jaccard for merging an unlearned wording into a learned one
    inf_kp_keys='0,6,tw,cw'        # kra184: wording keys tried - 0 = the whole span between the names, n = its last n bytes, tw = both name types + the last word; kra185: cw = LEARNED name classes + the last word
    inf_xs_readout=0               # kra185 READOUT (with inf_premises): cross-sentence reading - article subject / pronoun / adjacent-sentence records, raw and with known-pair keys
    inf_st_readout=0               # kra185 READOUT (with inf_premises): self-trained extractor on real prose - naive Bayes over bytes + learned classes, trains only on rule-confirmed facts (guarded) against self-feeding
    inf_st_tau=0.95                # kra185: classifier write threshold
    inf_st_rounds=3                # kra185: benchmark documents arrive in this many chunks (sleeps)
    inf_st_cap=200000              # kra185: at most this many labelled memory records
    inf_tv_readout=0               # kra185 READOUT (with inf_premises): two-view relation encoder - label-free InfoNCE on name pairs met in 2+ wordings, kNN vote against raw byte trigrams at matched coverage
    inf_tv_dim=32768               # kra185: hashed byte-trigram features
    inf_tv_steps=400               # kra185: InfoNCE steps (batch 256, CPU)
    inf_tv_gate=0                  # kra186 READOUT (with inf_tv_readout): an extra arm - the learned (JEPA) choice kept only when it is among the raw byte-trigram vote's top 3 relations (offline: precision 0.875 -> 0.95 at 73% kept)
    inf_xc_readout=0               # kra186 READOUT (with inf_premises): cross-sentence pairs - context level (are they related) x structure level (which relation), trained on the distant set
    inf_xc_cap=300000              # kra186: at most this many labelled cross-sentence training pairs (and as many NONE) from the distant set
    inf_xc_docs=100000             # kra186: distant documents read for the cross-sentence training counts
    inf_tp_readout=0               # kra187 READOUT (with inf_premises): linear probes on the trunk's passage codes - pronoun class (subject -> possessive), name gender, entity type against byte trigrams
    inf_premises_score_readout=0   # kra187 SPEED: >0 and inf_rti_policy random - the trunk scores only this many new distant records (surprise readout); the writes' pool is unchanged
    inf_rollout_ctx_every=1        # kra187 SPEED: the generalisation diagnostic (kra157, readout only; 569 s a full sleep on GPU kra182) runs at every Nth full sleep
    inf_epi_cloze_lean_every=1     # kra187 SPEED: the real-text cloze readouts in LEAN sleeps run every Nth lean sleep (0 = never; full sleeps still run them; 81 s a lean sleep)
    inf_belief_familiar=0          # kra188: the system answer path says PROBABLY only about a subject the reader has recorded facts for (GPU kra186 visit 3: never-read families PROBABLY 0.53)
    inf_epi_hop2_free=0            # kra189: free the memory two-step tier's closure when a new episodic memory is built; the tier then answers in the same sleep only
    inf_kmc_rulej_adopt_keep=-1.0  # kra189: >= 0 - an ADOPTED rule is kept while the same program stays right on at least this share (hysteresis; adoption still needs inf_kmc_rulej_adopt_min)
    inf_trunk_vc=0.0               # 27 Dec kra190 MODEL CHANGE: weight of the word-free TRUNK VARIANCE/COVARIANCE term on real-text byte spans (inference.trunk_vc; 0 = off)
    inf_trunk_vc_span=32           # kra190: bytes per pooled span
    inf_trunk_vc_after=-1.0        # kra190: >= 0 - the trunk variance/covariance weight from visit 2 on (critical period); -1 = inf_trunk_vc throughout
    inf_trunk_span=0.0             # 28 Dec kra192 STAGE 1 MODEL CHANGE: weight of the trunk SPAN JEPA (inference.trunk_vc.span_jepa; 0 = off)
    inf_trunk_span_rows=0.25       # kra192: share of the real rows given the masked pass
    inf_trunk_span_len=16          # kra192: bytes masked
    inf_trunk_span_gap=4           # kra192: the predicting state sits this many bytes after the span
    inf_trunk_span_byte=95         # kra192: the mask byte ('_')
    inf_trunk_span_lr=3e-4         # kra192: the predictor head's own Adam rate
    inf_trunk_span_after=-1.0       #   28 Dec kra195: >= 0 = the span JEPA weight after visit 1 (a critical period; -1 = inf_trunk_span throughout)
    inf_trunk_ref=0.0              # 29 Dec kra197 MODEL CHANGE when > 0: weight of the trunk REFERENT JEPA (inference.trunk_vc.ref_jepa): a later exact byte repeat masked,
                                   #   the state a few bytes after it predicts the pooled latent of the FIRST occurrence (local toys: description +0.07 on 4 seeds; real prose untested at scale)
    inf_trunk_ref_rows=0.125       #   kra197: share of the real rows given the masked pass (an eighth, as the span JEPA after the kra193 memory warning)
    inf_trunk_ref_len=8            #   kra197: bytes of a repeat (the mention)
    inf_trunk_ref_gap=4            #   kra197: the predicting state sits this many bytes after the masked repeat
    inf_trunk_ref_lr=3e-4          #   kra197: the predictor head's own Adam rate
    inf_trunk_ref_behave=0         # 29 Dec kra197 READOUT: behavioural minimal pairs - does the trunk's next-byte prediction move with who is meant (description, pronoun;
                                   #   the full name as positive control)? After arXiv 2612.44217: probe-decodable is not used
    inf_trunk_ref_behave_n=200     #   kra197: pairs per kind
    wake_mem_every=0               # kra190 WAKE MEMORY PROFILE (readout): every N-th wake step, GPU memory allocated after each loss term, before / after the backward and after the distillation step (0 = off)
    inf_kmc_rulej_null_shuffles=1  # kra191: > 1 - the rule-adoption null averages this many shuffles; below 20 examples a rule must beat the worst shuffle by 0.2 (not 3x one shuffle); a relation once found stays searched (planted examples as a fallback)
    kf_chunk=0                     # kra190 MEMORY: > 0 - the Fisher hook squares its fp32 input copy this many rows at a time (same statistics, other summation order; 0 = whole copy as before)
    mem_lean=0                     # 2 Jan kra210b MEMORY, same results (GPU kra209c: allocator warnings early in sleeps 2-3; wake peak 77.7 -> 79.9 GB):
                                   #   the wake's CUDA cache released as each sleep starts; the MEMORY AFTER THE WAKE readout's episode tables
                                   #   to CPU RAM when inf_epi_recall_free fires (back for its readout); the epimem tables cast to float16 in
                                   #   the copy; per-domain Fisher factors stored in CPU RAM; dream-queue rows copied, not views of a batch;
                                   #   the span JEPA's masked forward after the main backward (gradients add up as before)
    inf_epi_recall_free=0          # kra190 MEMORY: 1 = after the wake-start precompute (every pool question recalled once), the episodic memory's GPU scope is let go for the rest of the wake (cache-only recall; the two-step closure dropped)
    inf_gist_noise=0.5             # kra173: input noise (relative norm on the unit code)
    inf_gist_w=0.1                 # kra173: weight of the gist loss in the wake
    inf_gist_rows=16               # kra173: recorded facts per wake step
    inf_gist_tau=0.1               # kra173: InfoNCE temperature
    inf_gist_lr=1e-3               # kra173: the predictor's own Adam learning rate
    inf_mix_jdfinal_unc=0          # kra173 DREAM CHOICE BY UNCERTAINTY: the k dreamed per cue = the k least sure (predictive entropy) of the cue's top N (0 = off; preset 4)
    inf_epi_trunk_end_pick=0       # kra173 TRUNK END PICK (MODEL CHANGE, answer path): the chosen start's answer ends where the trunk puts its end mark (kra172c GPU: TRUE source F1 0.81 vs 0.77)
    inf_exc_ctx_all=0              # kra174: many-context premise rows over EVERY recorded fact (not only the dreamed chains' subjects)
    inf_exc_ctx_n=600              # kra174: many-context rows per sleep in inf_exc_mode 'ctx_only' (no counterfactual rows)
    inf_gist_mdl=0                 # kra174 MDL GATE: a held-out share of each relation's facts never trains the gist; bits per held fact gist vs store; a relation worse twice is left to the store
    inf_gist_hold=0.2              # kra174: the held-out share (by hash of subject and relation)
    inf_exc_ctx_para=0.0           # kra175: share of the many-context rows asked in another phrasing the relational module merged with the fact's relation
    inf_kmc_rulej_zema_align=0     # kra175: last sleep's route J anchor codes moved into today's code space by a ridge map before smoothing
    inf_chain_answer=0             # kra175: readout of the chaining answer path (familiar subjects only, clean-up margin, MDL gate fail-closed)
    inf_chain_answer_m='0,0.02,0.05,0.1'   # kra175: clean-up margins reported by that readout
    inf_chain_answer_live_m=0.0    # kra177: the chained answer joins the combined rule-world answer (after route J and step by step) when its clean-up margin >= this (0 = off)
    inf_gist_centre=0              # kra175: the gist's codes centred like route J's (minus the mean over the recorded names)
    inf_gist_noise_read=0.0        # kra175: extra noise of this size INSIDE the gist predictor's read subspace (offline level 0.58)
    inf_gist_bank=0                # kra175: every recorded name's code (the sleep's, no gradient) as extra negatives in the gist's wake loss
    inf_gist_comp_share=0.0        # kra175: share of the gist's wake rows drawn from composite relations
    inf_gist_bank_centre=0         # kra176b: raw bank codes centred on their own mean, live codes on a running live mean (a shared shift no longer beats a stale bank)
    inf_gist_hardneg=0             # kra176b: this many other recorded answers of the batch's relations added as live hard negatives each gist step
    inf_gist_gate_strikes=2        # kra176b: MDL strikes before a relation goes STORE ONLY and leaves the gist's training (1 = from the first judgement)
    inf_gist_stopgrad=0            # kra177: no gradient into the gist's answer / negative codes (only the subject side shapes the trunk)
    inf_gist_sleepfit=0            # kra177: predictor-only steps each sleep on frozen codes of every recorded name (0 = off)
    inf_gist_chain=0               # kra177: composites with a rule route J found predicted by the single-hop predictors applied twice (no snap)
    inf_epi_fast=0                 # kra177: faster episodic memory build - batched span keys, length-sorted passes, no discarded segmentation (same results)
    inf_epi_timing=0               # kra177: stage timings of the episodic memory build (readout)
    inf_vec_reads=0                # kra178: per-row reads of a batch's logits copied to the CPU once per batch (same tensor ops, bit-identical values)
    inf_epi_bs=32                  # kra179: rows per trunk pass in the episodic readers (greedy answers, pointer features, end pick, answer bits); right padding on a causal trunk, so a row's logits do not depend on it (local check: identical); fewer passes when larger
    mix_qblk=0                     # kra179b BLOCKED QUERY PATH: with mix_query the delta blocks ran the full T x T fp32 solve (the start-up timing only timed the non-query path); 1 = also time the query path's blocked form (blocked WY solve + blocked causal read, same recurrence) and use it where faster and within 1e-3
    inf_mem_twostep_tier=0         # kra182 MEMORY TWO STEPS tier (readout): the combined rule-world answer asks the episodic memory 'A r1' -> B, 'B r2' -> C (route J's plan) where route J and the step by step abstain
    inf_epi_query_fast2=0          # kra179 FAST QUERY: the memory query's question pass, re-read pass, recall re-alignment states and BM25 rows on fast passes with one copy per batch (same values; step-2 precompute 58-73 s a visit)
    inf_kmc_rulej_beam=0           # kra171 BRIDGE BEAM readout: route J's composite summed over the first hop's top-k bridges (vs one bridge / the latent guess)
    inf_kmc_rulej_beam_t=0.05       # kra171: the beam's softmax temperature over cosines
    inf_kmc_rulej_excite=0         # kra169 WORLD-MODEL READOUT: consequence model W(A, B, rule) -> C trained on chains as read vs with counterfactual edits (excitation), on held-out edits
    inf_kmc_rulej_excite_steps=1500  # kra169: training steps of each consequence model
    inf_kmc_rulej_resid=0          # kra166b RESIDUAL ROUTE J readout: each relation as A + f_r(A) beside the direct operator, an inverse head, drift across sleeps
    inf_epi_drift_plato=0           # kra171b PLATO'S KEY readouts (arXiv 2612.33762): centred rotation + scale in the KEY DRIFT GRID; chained maps over two sleeps vs direct
    inf_epi_shape_prior=0           # kra172 TRUNK SHAPE PRIOR readout (paraphrases): + lam x log P_trunk(the candidate start's first byte | the question alone)
    inf_epi_trunk_ends=0            # kra172 TRUNK ENDS readout: candidate answer ends scored by the trunk reading 'sentence question answer.' (no new weights)
    inf_epi_twostep_beam=0          # kra171 TWO STEPS, BEAM readout: hop 1's top k answers (joint scoring) each ask hop 2, p1 x p2 summed by final string (0 = off)
    inf_epi_softgate=0              # kra171 SOFT FAMILIARITY GATE readout: no abstention before recall; confidence x g(surprise of the unknown span) >= t, vs the hard gate
    inf_epi_softgate_s=0.5          # kra171: the soft gate's sigmoid scale (nats per byte)
    inf_epi_ptr_mix=0               # kra170 MIXTURE JOINT SCORING: P(answer) = sum over recalled sentences of P(sentence | question, the hybrid recall score / T) x P(answer | sentence)
    inf_epi_ptr_mix_t=1.0           # kra170: the mixture temperature before the recall fit sets it
    inf_epi_ptr_subj_gate=0         # kra172 GATED SUBJECT ANCHORING: the subject features off where the question's words match 4+ bytes in the context (GPU kra171c v1: anchoring off 0.65 vs on 0.61 on same wording, 0.08 vs 0.15 on rewordings)
    inf_epi_ptr_bil=1               # kra171c: 0 = ALIGNMENT-ONLY POINTER - the trunk's bilinear term dropped from the pointer score (training and answers)
    inf_epi_ptr_temp=0              # kra170 LEARNED TEMPERATURE of the pointer's z-scored trunk term (z over n candidates is at most sqrt(n - 1))
    inf_epi_ptr_end=0               # kra170 END POINTER: a learned end given the start (trunk states + boundary features, the rule end as a prior), trained on taught facts' gold ends
    inf_epi_pointer_shift=0.0       # kra170 SHIFTED WORDINGS: share of self-made pointer questions with the first unit dropped / another sentence before / the last unit dropped
    inf_epi_recall_fit=0            # kra170 FITTED RECALL WEIGHTS: relation and BM25 weights + the mixture temperature, grid-searched each sleep on taught facts
    inf_epi_recall_fit_n=800        # kra170: taught facts used by the recall fit
    inf_epi_ptr_fzcache=0           # kra170 FEATURE CACHE: the pointer's trunk states reused across a sleep's readout variants (same answers, less time)
    inf_epi_selfteach_release_grad=2  # kra168d: sleeps running the trunk alone must be right before a graduated fact is RELEASED (GPU kra168b: released after 2, 0.38 still answered)
    inf_epi_selfteach_release=0    #     kra166b: 1 = a graduated fact's sentence leaves the episodic memory (store item flagged 'epirel'; the store itself unchanged)
    inf_epi_lattice_nostart=0      # kra165w: 1 = the learned START shortlist off (the pointer keeps the byte reader's name starts, as kra165o; GPU kra165v
                                   #   visit 1: stage-2 F1 0.28 vs kra165o 0.34, wrong place 0.57 vs 0.52, TIME F1 0.18 vs 0.37); the end chooser stays; the stage-2
                                   #   readout adds a LATTICE ATTRIBUTION (start shortlist / name starts x end chooser / rule ends, same questions); 0 = kra165t
    inf_epi_lattice_inv=0          # kra165u WORD-FREE INVENTED ANSWERS for the lattice's swapped items: 0 = invented syllables (kra165t); 1 = new units
                                   #   sampled from a byte 3-gram model of the byte reader's own name-span units of each learned byte class, the classes
                                   #   and answer lengths (1-3 units) drawn as the TAUGHT facts' answers start and run (no syllable list, no digit or
                                   #   capital rule); syllables when fewer than 20 taught answers
    inf_epi_qtime=0                # kra165r QUERY TIMING readout: the step-2 precompute's time by stage of the memory query (device-synchronised)
    inf_epi_ans_unit=0             # kra165r: an answer starting at a token that is not a name: the longest run of 1-4 tokens (inner separator between) that
                                   #   recurs as a unit in the stored sentences ('1980 Summer Olympics'), else the token alone
    inf_epi_unk_tok_spans=0        # kra165n: the never-read-token rule (when active) looks only at the tokens of the question's name spans
    inf_epi_recall_rel=0.0         # kra165g RELATION-AWARE RECALL: among the top inf_epi_recall_rel_n candidates by the name key, re-rank by key
                                   #   logit + this x cosine between the question's state after the name and each episode's stored value
    inf_epi_recall_rel_n=16
    inf_epi_pointer_batched=0      # kra165h: the pointer's training steps in one padded pass (speed; same items and loss)
    inf_epi_fam_q=0.0              # kra165h ADAPTIVE FAMILIARITY CUT: raised each build so anagrams of stored name spans pass at most this share
    inf_epi_retain_pairs=0         # kra165h PAIR FLOOR in retention: also keep the best sentence of each neighbouring name-span pair
    inf_epi_pointer_self_recall=0  # kra165d: self-made pointer questions read through the memory's own recall (top k, as at test time)
    inf_epi_pointer_steps_scale=0  # kra165d: pointer steps in proportion to the items (inf_epi_pointer_steps per 800 items, not fewer)
    inf_mix_bymask=0               # kra165d WORD-FREE MIXING MASK: shared units from the byte reader's tokens, not alphanumeric word runs
    inf_store_split_readout=0      # kra165d readout: the store's sentence split by LEARNED boundaries (a separator / edge byte other than the
                                   #   inner one, followed by it or a line end in >= 0.9 of reads, ending lines at >= 2x the mean) vs the [.!?] rule, on the windows read
    inf_epi_wake_readout=0         # kra165 MEMORY AFTER THE WAKE readout: the previous memory asked the same questions by the trunk the wake left behind (fixed cut vs re-aligned)
    inf_epi_drift_grid=0           # kra164c KEY DRIFT GRID readout: whitening depth x fitting anchors x map (none / rotation / ridge / rank-64 / MLP), span-alone and contextual keys
    inf_epi_drift_anchors=24000    #     anchors kept per key type when the grid is on (3000 otherwise)
    inf_epi_reading=0              # kra163g READING FROM CONTEXT readout: decoding with the TRUE source sentence, decoding split by whether the recall
                                   #   holds the answer, and a learned pointer over the context bytes (evaluation only)
    inf_epi_retain='recent'          # kra163 RETENTION: which stored sentences the episodic memory is built from when they outnumber inf_epi_n:
                                   #   'recent' = the last inf_epi_n; 'gainneed' = novelty tag at first sight + verified use, with a floor
                                   #   (every name span keeps its best sentence) - offline: recall 0.92 vs 0.38 at a quarter of the room
    inf_epi_retain_lam=1.0         #     weight of the novelty tag against the use count
    inf_epi_use_decay=0.7          #     verified-use counts decay by this factor each sleep
    inf_epi_use_verify=1           #     count a recall as use only when the recalled sentence held the answer (check before strengthening)
    inf_epi_cmax_q=512             #     kra159b: a query span may match at most this many stored episodes
    inf_epi_lr=0.003               #     adapter rate
    inf_rollout_gkey_famh=256      #     familiarity key map: hidden width (0 = linear); trained with a margin so other names score low
    inf_rollout_gkey_famm=0.4      #     familiarity margin (offline: never-read open 0.10, AUC 0.97 vs 0.30, 0.91 with the content keys)
    inf_rollout_jepa=0             #   kra162 JEPA ROLLOUT readout (with inf_rollout_gkey attn): two hops as predict the object's key - recall - predict
    inf_rollout_jepa_chain=0.3     #     weight of the two-step term on taught chains
    inf_rollout_jepa_steps=3000    #     predictor steps
    inf_distill_lchain=0            #   11 Nov READOUT: LATENT CHAINING - JEPA-style predictors over trunk name codes (P one-hop, Q learned composition), N training steps
    inf_distill_bridge_syn=0        #   11 Nov: 1 = bridge anchoring on the HELD-OUT chains only (inf_kgx_hold), half by hash, with one invented attribute each
    inf_distill_comp_probe=0        #   11 Nov READOUT: COMPOSITION PROBE - N chains of taught facts (A-B, B-C) with no conclusion for A-C, asked 'A is connected to'
    inf_distill_fu=0                #   11 Nov FACT UNITS (neurogenesis): N > 0 = up to N new units per block at each sleep, one per new taught fact, keyed on its
                                    #     question context; the question rows train ONLY the fact units (the trunk takes no question gradient)
    inf_distill_fu_max=1024         #     reserve of fact units per block
    inf_distill_fu_tau=0.5          #     cosine threshold: a unit fires where cos(MLP input, its key) > tau
    inf_distill_fu_q=0.99           #     per-unit threshold: this quantile of the unit's cosine on ordinary stored text (inputs centred)
    inf_distill_fu_g=4.0            #     initial gain (trained, >= 0)
    inf_distill_fu_lr=3.0           #     Adam lr of the fact units = cfg.lr x this
    inf_distill_ns_probe=0          #   11 Nov READOUT: NULL SPACE PROBE - share of a question-row gradient inside the old domains' high-energy mlp_out input directions
    inf_distill_bridge=0            #   11 Nov BRIDGE ANCHORING: N > 0 = up to N shared descriptors (taught facts about the bridge, no chain partner) in both hops' question rows
    inf_distill_conc_ctl=0          #   11 Nov: 1 = every conclusion held back from the question rows (composition test)
    inf_distill_pd_probe=0          #   11 Nov READOUT: SOURCE IN CONTEXT - taught and never-taught facts answered without vs with their stored source sentence before the question
    inf_distill_wake_pd=0           #   11 Nov PROMPT DISTILLATION (after Kujanpaa et al.): 1 = soft targets - the teacher (no gradient) reads the fact's stored source
    inf_distill_read=0.0            #   13 Dec kra125 READING CURRICULUM: share of wake question rows made OPEN-BOOK (the fact's own stored source sentence + another fact's, random order, then the question in a different wording; loss on the answer) - the trunk learns to read from its own reading environment
    inf_distill_read_same=0         #   14 Dec kra126: the reading curriculum's second sentence names the SAME subject (another fact's source), so the relation must pick the answer
    inf_distill_read_swap=0.0       #   14 Dec kra128 NAME-SWAPPED READING ROWS: this share of open-book rows gets fresh made-up names for the subject and the answer (source,
                                    #   other sentence and question), half with a filler sentence before the question - the answer cannot be recalled, only READ
    inf_distill_read_varset=0.0     #   14 Dec VARIATION SETS: this share of name-swapped rows also hold the same source sentence with OTHER fresh names (same frame, new fillers)
    inf_distill_read_stage=0        #   14 Dec STARTING SMALL: swapped rows' stages last this many question-row steps (0 source alone, 1 + other sentence and filler, 2 + variation sets); 0 off
    inf_distill_vexp=0.0            #   14 Dec VIOLATED EXPECTATIONS: a closed-book row whose first answer byte the trunk predicted confidently (p > 0.5) and wrongly is weighted x(1 + this)
    inf_distill_read_xinv=0.0       #   14 Dec kra127 CROSS-WORDING INVERSE HEAD (INTACT): in an open-book row, from the trunk's states at the ends of the two names
                                    #   in one statement (the source sentence or the question+answer), name the OTHER statement's relation bytes (in-batch contrast); weight
    inf_distill_read_xinv_sadl=0.0  # 15 Dec kra137: ANTI-COLLAPSE on the cross-wording head's codes before their L2 norm (- log excitation, after SADL), weight
    inf_spread_readout=0            #   14 Dec READOUT (after SADL, arXiv 2611.21596): every N wake question-row steps, the spread of the trunk's states at each block's input BEFORE
                                    #   its normalization vs after (effective rank, excitation), and of the cross-wording head's codes before vs after their L2 norm - hidden collapse; 0 off
    inf_index_readout=0             #   14 Dec MERGE READOUTS (brain-style simplification): on the complete-then-verify questions, one index with two keys (byte identity +
                                    #   whitened code) vs the trunk / code alone; familiarity + recollection as one judgement; storage by surprise vs a random half
                                    #   sentence(s) before the question, the student the question alone; KL at temperature inf_distill_wake_pd_T on the answer bytes
    inf_distill_wake_pd_T=2.0       #     distillation temperature (the paper's best: 2)
    inf_distill_wake_pd_ce=0.0      #     + this x cross-entropy on the true answer bytes (0 = soft targets only)
    inf_distill_align=0.0           #   12 Nov VIEW ALIGNMENT (after LLM-JEPA; toy: facts only READ answered 0.64 -> 0.88): > 0 = + this x (1 - cosine) between the
                                    #   trunk's last-block state where a question row predicts its answer and the state where the fact's DECLARATION predicts it
                                    #   (its stored source sentence, else 'A r ans.'), taught facts only; the control fifth never gets an alignment row
    inf_distill_align_detach=1      #     1 = the declaration's state is a stop-gradient target (reading is left alone); 0 = both sides trained (the toy)
    inf_distill_align_src=1         #     1 = the declaration is the fact's stored source sentence when its answer is found there; 0 = always 'A r ans.'
    inf_distill_align_lf=0          #   12 Nov LABEL-FREE ALIGNMENT (toy B: never-asked facts 0.79 -> 0.92): 1 = half the never-asked control facts (second hash) are
                                    #     ALIGNED too (question -> declaration, no answer label); the other half stays the pure control
    inf_distill_align_para=0        #   12 Nov PARAPHRASE ALIGNMENT (toy: never-taught facts asked in a paraphrase 0.61 -> 0.82): 1 = taught facts also asked with
                                    #     each paraphrase of their relation the relational module merged from the text, aligned to the stored declaration (no labels)
    inf_distill_multiphrase=0       #   2 Dec MULTI-PHRASING: > 1 = each fact's distillation wordings spread over up to this many phrasings of its relation (the relational module's merges; test paraphrases never taught)
    inf_distill_false_probe=1       #   12 Nov READOUT: FALSE MEMORY PROBE - questions about facts never read (fresh names; known subjects with a relation they lack)
    inf_distill_false_probe_n=64    #     questions per group (fresh names / missing relations / known facts; 32 before 12 Nov, 23:00); + the ABSTENTION readout
    inf_fm_gate=0                   #   3 Dec kra70 FAMILIARITY GATE (answer rule): answer (A, r) only if the fast store has read A and the name memory
                                    #     holds a fact of relation r for A, else 'unknown'; readout [DISTILLATION, FAMILIARITY GATE] on the false-memory probe
    inf_fm_cost=0                   #   3 Dec kra71 READOUT: [DISTILLATION, GATE COST] - planted facts read but not recorded: right answers the gate would block
    inf_fm_fresh_unread=0           #   3 Dec kra71: the false-memory probe skips made-up names the fast store has read (they are not never-read)
    inf_fm_evid_para=0              #   4 Dec kra74: the evidence gate also accepts a read sentence 'A r2 ...' whose relation r2 the relational module merged with r
    inf_fm_answer_read=0            #   4 Dec kra74 SYSTEM ANSWER readout: the read sentence's object where a read sentence exists, else the gated trunk answer
    inf_fm_consol=0                 #   5 Dec kra75: ledger of facts answered right from the read sentence, asked again at later visits (trunk / store / recorded / unknown)
    inf_fm_consol_n=64
    inf_distill_probe_recog=0       #   10 Dec kra97 (readout): with inf_distill_probe_n > 32, k > 0 = RECOGNITION ANSWERING - the answer among k names read in the relation,
                                    #     raw and PMI against no subject, margin-gated on a calibration half ([CONSOLIDATION, RECOGNITION])
    inf_distill_wake_rp=0.0         #   10 Dec kra99 RETRIEVAL PRACTICE (MODEL CHANGE when > 0): question rows of taught facts the trunk recognises (first among 10) but cannot
                                    #     write out, in a taught wording, drawn x this often next visit (same row budget) ([RETRIEVAL PRACTICE])
    inf_distill_probe_cands=0       #   10 Dec kra99 (readout): recognition from candidates found WITHOUT labels (known names in stored sentences naming the subject + the
                                    #     trunk's greedy completion): coverage, first, gate ([CONSOLIDATION, RECOGNITION FROM FOUND CANDIDATES])
    inf_lmem=0                      #   11 Dec kra100 (readout, with inf_distill_probe_n > 32): LATENT MEMORY OVER THE MODEL'S OWN STORE (latmem.py) - stored sentences keyed by
                                    #     a learned code; lookup, memory answers, abstention on fresh names, COMBINED BELIEF at 1/2/5% false, keys across visits, RESOURCES
    inf_lmem_n=8000                 #     stored sentences in the latent memory (the probe facts' sources always in)
    inf_lmem_steps=1500             #     encoder training steps at each sleep
    inf_rhead=0                     #   11 Dec kra101 (readout, with inf_distill_probe_n > 32): k > 0 = RETRIEVAL HEAD - a head on the trunk's statement states trained on taught
                                    #     facts (bare wording), tested among k names in the test wording on probe and control facts vs the raw trunk ([RETRIEVAL HEAD])
    inf_rhead_train=600             #     taught facts the head trains on at each sleep
    inf_rhead_steps=800             #     head training steps
    inf_cverify=0                   #   11 Dec kra102 (readout, with inf_distill_probe_n > 32): k > 0 = COMPLETE, THEN VERIFY - the trunk's top inf_cverify_top of k names, each
                                    #     statement looked up in the stored sentences by a hold-both code; support AUC (wrong / fresh / unstored), belief at 1/2/5% false
    inf_cverify_top=3               #     trunk candidates verified per question
    inf_cverify_steps=1500          #     code training steps at each sleep
    inf_cverify_top2=0              #     11 Dec kra103: > 0 = the readout also reported with this many trunk candidates verified (e.g. 10; one lookup pass)
    inf_cverify_n=200               #     11 Dec kra103: taught probe facts asked (control facts 3/4 of this, fresh names half)
    inf_cverify_jepa=0              #     11 Dec kra103: 1 = the same readout ALSO with the memory code trained as a proper JEPA (context encoder + predictor ->
                                    #       EMA target encoder under stop-gradient, latent prediction loss, no negatives, SIGReg) - [... JEPA CODE ...] lines
    inf_cverify_jepa_sig=0.05       #       SIGReg weight on the context embeddings (LeJEPA's lambda)
    inf_cverify_jepa_ema=0.996      #       target encoder EMA momentum at the start (rises to 1 by the last step)
    inf_cverify_jepa_sigs=''        #       11 Dec kra103b: a comma list of SIGReg weights, one JEPA arm each (e.g. '0.5,2,8'); '' = inf_cverify_jepa_sig only
    inf_cverify_jepa_regs=''        #       11 Dec kra103c: anti-collapse term per JEPA arm instead of SIGReg - comma list of kind:weight, kinds vicreg (variance
                                    #         hinge + decorrelation, Bardes et al. 2022), svreg (variance floor on random projections), none; e.g. 'vicreg:1,vicreg:4,svreg:1'
    inf_cverify_jepa_loss='cos'     #       11 Dec kra103d: 'ln' = I-JEPA's loss (layer-normed target, smooth L1, prediction not normalised) with lookup centred
                                    #         on the store's mean key; 'cos' = distance of normalised vectors (kra103/103c: collapsed to one shared direction)
    inf_cverify_dump=''             #       11 Dec kra103e: a path prefix - the readout's states, pairs and questions saved each visit (<prefix>_v<N>.pt)
    inf_cverify_dump_bytes=0        #       12 Dec kra111: 1 = also save per-byte last-block states and surprisal of the store and the statements (hierarchy tests)
    inf_cverify_white=0             #       11 Dec kra103f: 1 = both memory codes trained on the trunk's states WHITENED on the store's mean and covariance
                                    #         (offline s6 v3: contrastive 1% cap .24 -> .40; JEPA stops collapsing - .33-.35 with no negatives)
    inf_cverify_trace=0             #       12 Dec kra104b: 1 = COMPACT EVIDENCE TRACES readout (half the taught facts' sources evicted; byte / int8 latent traces)
    inf_cverify_open=0              #       12 Dec kra104a: k > 0 = the check with the trunk's OWN candidates (top k first bytes, greedy) instead of a list
    inf_cverify_open_n=150          #         questions per group for the open-candidate readout
    inf_cverify_chain=0             #       12 Dec kra105: n > 0 = TWO-STEP answers, each step verified (n chains with both premises stored, n/2 with one removed, fresh)
    inf_ws_bs=64                    # 12 Dec kra106 SPEED: rows per forward pass in the state / candidate-scoring / generation helpers (512 on an 80 GB GPU; results unchanged)
    inf_distill_no_superseded=0     #   12 Dec kra119 MODEL CHANGE: a recorded fact superseded by a newer record (same subject and relation, reading order) is no longer taught
    inf_distill_mct=0               #   12 Dec kra119 MODEL CHANGE: the newer fact taught with the trunk's own stale recall in front (memory-conditioned training)
    inf_weights_readout=0           #   12 Dec kra119: readout - FROM THE WEIGHTS (store and memory off): the composites the system wrote, and facts that moved (new vs old)
    inf_rule_steps_write_verify=0   #   12 Dec kra119 MODEL CHANGE: a new step write needs both premises supported by this sleep's memory code and not superseded
    inf_rule_steps_retract_contra=0 #   12 Dec kra117 MODEL CHANGE: an earlier step-by-step write is retracted only when its re-derivation gives a DIFFERENT gated answer (not when it abstains)
    inf_cverify_mdl=0               #   12 Dec kra117: readout - the store's DESCRIPTION LENGTH given the trunk and the memory check with redundant (predicted) sentences pruned
    inf_cverify_qtrain=0            #   12 Dec kra119: the memory code also trained to match the QUESTION ('A r ', no answer) to its source sentence (retrieval for open questions)
    inf_cverify_rag=0               #   12 Dec kra118: readout - k stored sentences nearest each question; the trunk reads candidate answers from them in context; verified
    inf_lean2=0                     #   12 Dec kra115 SPEED (readouts only): 1 = one name-memory readout per state (the configured value mode; no gate variant),
                                    #     one complete-then-verify candidate count (the larger)
    inf_cverify_extra_every=1       #   12 Dec kra115: the evidence readouts (updates, traces, two steps, own candidates) every N visits; trunk picks every visit
    inf_cverify_vouch=0             # 12 Dec kra107: 1 = THE TRUNK PICKS, MEMORY VOUCHES readout (the trunk's first answer, answered only where its statement is supported)
    inf_cverify_update=0            # 12 Dec kra109: n > 0 = FACTS THAT CHANGE readout (n taught facts get a newer rival sentence; trunk / support / recency rule)
    inf_distill_probe_rank=0        #   9 Dec kra95 (readout): with inf_distill_probe_n > 32, also the answer's rank among 10 candidates ([CONSOLIDATION, RANK])
    inf_distill_probe_n=32          #   9 Dec kra93 BIGGER CONSOLIDATION TEST (readout): taught / never-taught facts asked of the trunk alone after each visit
                                    #     ([CONSOLIDATION, BIGGER SAMPLE]; the first 32 are the usual ones, the rest from their own random stream)
    inf_fm_consol_pool=0            #   9 Dec kra93 BIGGER CONSOLIDATION TEST: per visit up to this many more planted facts read-not-recorded enter the ledger
                                    #     when the store holds their sentence with the right object (taught, a fifth held back as control); 0 = the 64-fact probe only
                                    #     (kra93 s6: only ~200 such facts exist, +15 entered - too few; use inf_distill_probe_n)
    inf_fm_ledger_gate=0            #   5 Dec kra78: the gate admits the TRUNK's answer for a taught ledger fact whose sentence the store has evicted
    inf_fm_ledger_conf=0.0          #   6 Dec kra81: the ledger gate admits the trunk's answer only if its confidence (first answer byte) is at least this
    inf_kmc_rulej_e2=0              #   6 Dec kra82: readout - latent search by energy over route J's operators (min over the K most likely bridges), energy abstention
    inf_kmc_rulej_belief=0          #   7 Dec kra88: readout - belief in the latent traces (direct energy = what was read, derived = the rule; on record / probably / no answer)
    inf_belief_traces=0             #   8 Dec kra89 (MODEL CHANGE when 1): route J / step / JEPA writes consolidated as BELIEF TRACES in the composite relation's own
                                    #     operator - a hinge pulls each written composite's direct energy down only to inf_belief_tau (never to a read fact's level);
                                    #     retracted writes are negatives (energy pushed above inf_belief_neg); replayed every sleep from the write ledger
    inf_belief_tau=0.3              #   8 Dec kra89: the energy a belief trace is pulled down to (read facts: about 0 under the 'cos' objective)
    inf_belief_neg=0.6              #   8 Dec kra89: the energy a retracted write is pushed above
    inf_belief_notrunk=0            #   8 Dec kra89 (MODEL CHANGE when 1): written composites are NOT taught to the trunk (all kept with the held-back control); the trunk learns only what was read
    inf_belief_answer=0             #   8 Dec kra89: readout - the SYSTEM ANSWER PATH: on record only from the store's provenance index (the key was read), else
                                    #     the latent energy decides (stored belief / on-the-fly derivation, each with its own label-free cut), else no answer
    inf_belief_gate=0               #   12 Dec kra108: 1 = MEMORY GATE on the system answer path - a PROBABLY answer is kept only when both premises of its chain are supported by memory;
                                    #     2 (kra113) = the cut also above 95% of NULL chains (subjects with no record or belief), plus a CUTS trade-off line
                                    #     3 (kra116) = and a chain over a SUPERSEDED premise (the reader recorded a newer answer for the same subject and relation) is not used
    inf_belief_gate_nq=0.95         #   12 Dec kra117: the null-chain quantile of the gate's cut (kra115 G4 v3 CUTS: 95% NEVER-READ .07 at -.12 right; 90% .10 at -.04)
    inf_belief_wrong_src=0          #   12 Dec kra120: readout - WHERE THE WRONG BELIEFS COME FROM (wrong rule, superseded premise, premise never read, read premise wrong), before and after the gate
    inf_mix_bynames=0               #   12 Dec kra120: MODEL CHANGE - the JEPA dream-pair selection takes its names from the byte reader (inf_units_mode bytes), not the capitalised-word rule; readout of both
    inf_rt_eval=0                   #   12 Dec kra121: readout - REAL-TEXT EVALUATION of the system: Re-DocRED questions (stated / document-level / unread / fresh) through candidates, memory over the whole store and the FRESH cut
    inf_rt_eval_n=150               #     questions per group
    inf_rt_eval_k=5                 #     stored sentences nearest each question that the trunk reads an answer from
    inf_rt_eval_mem=0               #     the newest N stored sentences as the memory (0 = the whole store; local checks: a cap for speed)
    inf_rtx_directed=0              #   12 Dec kra121: the real-text recall readouts ask the DIRECTED gold relations (the embed's own list is unordered: some questions were backwards)
    inf_rt_eval_nameidx=0           #   12 Dec kra122: the real-text system path also reads answers from up to N stored sentences that hold the subject's bytes (a name index, word-free)
    inf_rt_eval_hops=0              #   12 Dec kra122: RETRIEVAL-TIME RECURRENCE - with the name index, N sentences per bridge name; the trunk reads the answer with both sentences in context
    inf_rt_eval_read=0              #   13 Dec kra123: READING IN OTHER FORMS readout - copy (sentence, then the same sentence cut before the answer) and recognition (each byte name of the source sentence scored as the answer, with / without the sentence)
    inf_cverify_cloze=0             #   12 Dec kra122: the memory code also trained on N label-free CLOZE pairs - a stored real sentence's prefix up to a byte-name unit -> the sentence
    inf_belief_gate_rec=0           #   12 Dec kra122: the memory gate keeps a PROBABLY chain only when both premises are in the reader's records (GPU kra121 / local: most wrong beliefs pass through an unread, false premise)
    inf_bytes_chainread=0           #   12 Dec kra122: the byte reader reads a chain-form statement 'A r B > C' as 'A r C' (GPU kra121: chain-form composites recorded as (A, r, B) merged 'is a grandchild of' into 'is a child of')
    inf_belief_fly_q=0.75           #   8 Dec kra89: on-the-fly cut = this quantile of the derived energies of the system's own unrecorded answers
    inf_belief_fly_prec=0.0         #   8 Dec kra89b: when > 0 the on-the-fly cut is calibrated on the system's OWN RECORDS instead: the largest derived energy at which
                                    #     the derivation, run on recorded composite keys (bridges only, the record never used), reproduces the record with this precision
    inf_belief_rec_read=0           #   8 Dec kra89b: the provenance index also covers composites READ in the text of visited domains when the reader did not record them
    inf_belief_read_ex=0            #   8 Dec kra89c: belief traces also refit composites the reader recorded none of, on the composites READ in the text of visited domains
    inf_belief_null_q=0.0           #   8 Dec kra89d: when > 0 the stored-belief cut is capped at this quantile of the operator's best direct energy on subjects with no record or belief
    inf_belief_null_neg=0           #   8 Dec kra89e: when 1 the belief traces also push the best direct energy of subjects held nothing for (no record, no belief) above inf_belief_neg
    inf_lc=0                        #   8 Dec kra90 (readout): LEARNED LATENT COMPOSITION vs ENFORCED RULES vs both on the trunk's codes of the distant records (latcomp.py)
    inf_lc_belief=0.0               #   9 Dec kra90b (readout, needs inf_lc): BELIEF GATE - answer only when the learned composition's margin clears a threshold set
                                    #     on a calibration half of the test documents to keep answers right >= this share; reported on the other half
    inf_lc_few=0                    #   9 Dec kra90b (readout; also on whenever inf_lc_belief > 0): FEW-PAIR NAMING - relations named by 1/3/10/30 told pairs, or a diverse label budget picked without labels
    inf_lc_agree=0                  #   10 Dec kra96 (readout, with inf_lc_belief): AGREEMENT GATE - B LEARNED's answer only where the rule path (A ENFORCED) fires and picks
                                    #     the same candidate, then the margin threshold; plus B's right share where A agrees vs disagrees
    inf_lc_inst=0.0                 #   10 Dec kra98 (readout, with inf_lc): HOLD BOTH - the learned code also recognises its exact context from a damaged copy (20% of
                                    #     characters dropped) against the batch and its renamed twin, this weight (offline split-code sweep: +.12-.16 specifics, composition kept)
    inf_lc_mem=0                    #   10 Dec kra98 (readout, with inf_lc): LATENT MEMORY - the codes as keys of a memory of what was read: exact @1, read vs never-read,
                                    #     false recognition by memory size, vs the raw trunk state; across visits as stored / rotated / re-encoded ([LATENT MEMORY])
    inf_lc_hidden=256               #   kra90b: hidden size of the learned composition (compression test's small network: 16)
    inf_lc_dim=32                   #   kra90b: code size of the learned composition (small network: 8)
    inf_lc_every=2                  #     every N visits
    inf_lc_docs=2000                #     distant documents used (20% test, 34% of the rest told)
    inf_lc_steps=3000               #     composition training steps
    inf_lc_q=1500                   #     queries at most
    inf_kmi_bytenames=0             #   8 Dec kra90c (MODEL CHANGE when 1, with byte names): the key memory's subject and statement spans come from the byte-name reader, not the capital-letter regex _KMI_RUN
    diag_level=1                    #   8 Dec kra91: 0 = DIAGNOSTIC readouts off (only the core readouts the comparisons use); every diagnostic readout restores all random states, so 0 and 1 train identically
    inf_kmc_rulej_e2_k=8            #     bridges searched
    inf_kmc_rulej_e2_write=0        #   7 Dec kra84: MODEL CHANGE - ENERGY WRITES: where route J's greedy composite fails the margin gate, the latent search by energy
                                    #     proposes (B, C) on its lowest-energy path; written only when its energy is below the inf_kmc_rulej_e2_write_q quantile of the
                                    #     energies of NEVER-READ subjects (abstains otherwise), B holds a recorded r2 fact and no edit blocks it (needs inf_kmc_rulej_e2)
    inf_kmc_rulej_e2_write_q=0.05   #     the never-read energy quantile used as the cut
    inf_bench_swap=0                #   6 Dec kra82: readout - NAMES ARE REPLACEABLE: candidate stretches of the benchmark documents swapped for others; the trunk's surprise after
    inf_bench_swap_n=300            #     candidate mentions scored (gold names only score)
    inf_bench_swap_k=8              #     replacements per mention (the best fit and the median)
    inf_bench_swap_slot=0           #   7 Dec kra83: 1 = SLOT-MATCHED replacements (other candidates read after the same preceding word; random ones only to fill up;
                                    #     offline 0.66 against 0.60 random) + the change in the trunk's last-block STATE beside the change in bits, and the
                                    #     COMBINED score z(state change) - z(bits change): names change the state more but the predictions less
    inf_fm_evict_sim=0              #   6 Dec kra81: readout - every ledger fact asked as if its read sentence were evicted (the gate at several confidence thresholds)
    inf_mem_guard_gb=0.0            #   6 Dec kra80: the memory guard's limit in GB, the same on every card (0 = inf_mem_guard's share of the device, as before); never above 85% of the device
    audit_interf=0                  #   6 Dec kra80: INTERFERENCE AUDIT (platypus.audit) every N-th step: each loss term's gradient alone, cosines between terms (no training effect)
    inf_fm_teach_read=0             #   5 Dec kra76: facts answered right from a read sentence join the sleep's question pool (a fifth held back as control)
    inf_fm_evid=0                   #   4 Dec kra73 EVIDENCE GATE (answer rule, readout): the familiarity gate's second check also passes when the fast
                                    #   store holds a live sentence 'A r ...' (read, not recorded by the name reader); no confidence used
    inf_copy_probe=0                #   3 Dec kra70 READOUT: [IN-CONTEXT COPYING] - a random string written twice, a made-up fact stated then asked (trunk only)
    inf_copy_probe_n=48
    inf_copy_warm=0                 #  15 Dec kra129: COPY WARM-UP (max steps) before the first visit - repeated random strings, loss on the second copy only, own Adam; stops early when the second copy is cheap (the precursor of reading)
    inf_copy_warm_stop=1.0          #   bits a byte on the second copy (mean of the last 50 steps) that ends the warm-up early
    inf_copy_warm_lr=0.001
    inf_copy_warm_bs=16
    inf_copy_warm_lr_cap=0.0 # 15 Dec kra128b: the warm-up lr is capped at this x the main lr (0 = no cap); GPU kra128 diverged at 0.003 (main lr 0.0007)
    inf_copy_warm_guard=1.0  # 15 Dec kra128b DIVERGENCE GUARD: a rise of this many bits over the first 10 steps (median) restores the weights, lr / 4 (twice, then skip)
    inf_copy_keep_max=12.0   # 15 Dec kra128b: a copy-keep batch whose loss is over this (bits a byte) or non-finite adds no gradient
    inf_copy_keep=0.0   # 15 Dec kra131: COPY KEEP weight - copy rows ('abc | abc.', loss on the second copy) added to every k-th training step of every visit
    inf_copy_keep_every=4
    inf_copy_keep_bs=8
    inf_copy_params='all'   # 15 Dec kra134: 'blocks' = copy rows (warm-up and keep) train the mixing blocks only, not embeddings, n-grams, heads
    inf_rt_swap_n=0         # 15 Dec kra138 READOUT [REAL-TEXT SWAP CONTROL]: entities named twice in documents read, renamed; reading gap on the last mention (items)
    inf_rt_rename=0.0       # 15 Dec kra138 CONSISTENT RENAMING (MODEL CHANGE): share of training rows whose repeated byte-reader names get one fresh made-up string each
    inf_jepa_obj=0.0        # 15 Dec kra139 ONE JEPA OBJECTIVE (MODEL CHANGE): LeJEPA (centre of views + SIGReg) on two wordings of one fact and question ~ declaration (weight)
    inf_jepa_mv=0           # 17 Dec MULTI-VIEW READER JEPA (with inf_jepa_obj > 0): one LeJEPA term per fact with 2 GLOBAL views (the source and the question+answer
                            #   statements' relation spans) and 3 LOCAL views (the question's state where it predicts the answer, a half-span crop of each relation
                            #   span), every view pulled to the centre of the global views; replaces the two 2-view terms ('para', 'qd')
    inf_jepa_mv_center=1    # 17 Dec: trunk states centred and standardised (batch mean / std over all views, detached) before the projector
    inf_jepa_mv_sig=0.05    # 17 Dec: SIGReg weight (LeJEPA default), averaged over the views, 1024 directions
    inf_jd_rng_iso=0        # 17 Dec kra129: the JEPA dream selector trained on a forked, seeded torch stream (run's own random stream untouched; 1 in kra129)
    inf_win_sched=''        # 15 Dec kra140 STARTING SMALL (MODEL CHANGE): first-visit training windows cut to these lengths in turn, e.g. '64,128' (then full length)
    inf_copy_protect=0.0    # 15 Dec kra141 CLOSE THE SENSITIVE PERIOD (MODEL CHANGE): EWC-style pull of the copy circuit's weights to their post-warm-up values (weight)
    inf_rollout_diag=1      # 21 Dec kra162g LEAN SLEEP (readout-only; add to inf_lean_keys): 0 = the rollout route and the GENERALISATION DIAGNOSTIC
                            #   (with the episodic memory's readouts) are skipped; the episodic memory is still BUILT for the next wake (step 2)
    inf_lean_every=0        # 15 Dec LEAN READOUT SCHEDULE: the readout-only options in inf_lean_keys run every N-th visit and the last one (0 = every visit)
    inf_lean_keys='inf_cverify,inf_rt_eval,inf_index_readout,inf_compress_gain,inf_rt_swap_n,inf_bench_swap'
    inf_copy_mix=0.5        # 15 Dec kra136: with inf_copy_src 'mix', the share of copy rows that are random letters (the rest real text)
    inf_copy_src='random'   # 15 Dec kra133 (16 Dec kra145 'slots': real text, names replaced by fresh names; byte loss on the names only): 'mix' (kra135) = half text, half random letters; 'text' = the copied span is cut from REAL training text (warm-up: 8 batches drawn first; keep: the step's own batch)
    inf_copy_jepa=0.0       # 16 Dec kra145: with inf_copy_src 'slots', weight of the FRAME JEPA (LeJEPA views: mean trunk state over the first copy's frame bytes vs the second copy's, SIGReg; own projector)
    inf_copy_var=0.0        # 16 Dec kra145: with 'slots', share of VARIATION rows (the second copy has other fresh names in the same frame: no byte loss on its names, frame views only)
    inf_copy_frame_w=0.0    # 16 Dec kra145: with 'slots', weight of the byte loss on the frame (non-name) bytes of the second copy (0 = names only)
    inf_copy_jepa_sig=0.05  # 16 Dec kra145b: SIGReg weight of the frame JEPA (0.05 collapsed to effective rank 1.2 of 64 with ~8 view pairs a batch)
    inf_copy_jepa_pred=0     # 16 Dec kra146: frame JEPA with a PREDICTOR (first copy's code -> second copy's code, MSE, gradients through both sides as LeWorldModel) instead of the pull to the pair's centre
    inf_copy_jepa_queue=0    # 16 Dec kra146: SIGReg over the current codes plus a queue of this many past codes (detached), so the Gaussian test sees hundreds of codes, not ~16 (0 = off)
    pmuon_outside=0          # 16 Dec gradient-maths review: protected Muon whitens ONCE, after Newton-Schulz (P_G polar(u) P_A) instead of before and after; the model says the same step (cos 0.995+) at the logged protection strength
                                    #     (risk-coverage of the trunk's confidence, explicit refusals)
    inf_distill_gate_pool=0         #     kra24: the gate's keep-gq threshold calibrated on the last N sleeps' right answers together (0 = one sleep)
    inf_distill_gate_leak=0.0       #     kra22: if > 0 the GATED ANSWERS threshold is calibrated so at most this share of never-read questions get a stored name
    inf_distill_gate_q2=0.0         #     kra22: a SECOND calibrated gate printed beside the first (0 = off); kra22 sets q 0.9 and q2 0.75 for continuity
    inf_distill_gate_q=0.75         #     GATED ANSWERS readout: the trunk answers only above the confidence threshold that kept this share of its right answers
                                    #     at the PREVIOUS sleep (calibrated there, applied to the new questions: out of sample); a decision rule, no training change
    inf_compress_gain=2             #   12 Nov READOUT: COMPRESSION GAIN (inference.compress) every N visits (default 2 from 12 Nov, 23:00; 0 = off): does the trunk compress text better once a
                                    #     pattern is in place - binding gain at joins of capitalised words (units) and mutual compression gain between
                                    #     mentions (links), against the Re-DocRED gold mentions of the embedded documents read (needs inf_bench)
    inf_compress_n=600              #     joins sampled (pairs: up to 10x as many)
    inf_extract_gain=0              #   13 Nov READOUT: EXTRACTION GAIN inside the compression-gain readout (inference.compress): does a candidate record (two names in one
                                    #     sentence and the words between) save the trunk bits where the names meet again, more for related pairs? (needs inf_compress_gain)
    inf_extract_n=1500              #     candidate records sampled
    inf_sstore=0                    #   13 Nov SURPRISE-GATED STORE (MODEL CHANGE when on): real-text sentences enter the fast store only if the trunk finds
                                    #     them surprising - bits per byte under the current model (the visit's slot) at or above the visit's running
                                    #     (1 - inf_sstore_q) quantile; SLIMM: what the cortex already predicts is not stored as an episode (offline:
                                    #     27.0 new true facts per 100 records kept vs 21.6 at random)
    inf_sstore_q=0.5                #     share of scored sentences admitted
    inf_sstore_n=64                 #     sentences scored per store call at most (the rest admitted at rate inf_sstore_q at random)
    inf_sstore_warm=50              #     sentences per visit admitted ungated while the visit's running quantile warms up
    inf_sstore_win=100              #     the running quantile is over the visit's last N scored sentences (the trunk's surprise falls as it learns)
    inf_premises=0                  #   13 Nov READOUT: PREMISES AT SCALE (inference.premises) every inf_premises_every visits: a SEPARATE record store reads
                                    #     DocRED's distant Wikipedia set (inf_premises_path, 101,873 documents, a 1/inf_premises_visits share more per visit) plus
                                    #     the benchmark documents read; TYPES by record-level compression (three-way block model, warm-started visit to visit),
                                    #     RELATION cue, the TRUNK's surprise per record, PREMISE precision by policy and A-C INFERENCE through a shared name by
                                    #     policy (offline: types purity 0.50 -> 0.72 with 28x the records; premise precision 0.60 at 5%)
    inf_premises_path=''            #     train_distant.json(.gz) (the notebook downloads it); empty = benchmark documents only
    inf_premises_every=2            #     visits between readouts
    inf_premises_visits=10          #     the distant set is spread over this many visits
    inf_premises_k='4,16'           #     name classes of the block models fitted (wording classes inf_premises_m)
    inf_premises_m=128
    inf_premises_score_max=400000   #     new distant records scored by the trunk per readout at most (sampled)
    inf_premises_ac_max=600000      #     A-C inference over a fixed sample of at most this many scored records (time)
    inf_premises_typed=0            #   13 Nov READOUT (with inf_premises): TYPED INFERENCE - universal schema relations, a relational-wording scorer, typed coupled
                                    #     inference and typed hop 2 on the premises store (tools/typed_infer.py offline: 0.160 vs 0.108; hop 2 0.196 vs 0.14)
    inf_premises_typed_n=80000      #     distant records sampled as premises for typed inference (time)
    inf_premises_typed_train=200000 #     records the relational-wording learner trains on
    inf_rti_write=0                 #   13 Nov END-TO-END REAL-TEXT INFERENCE (MODEL CHANGE when on; needs inf_premises): premises chosen label-free from the
                                    #     premises store, A-C inferred through a shared name (2+ bridges), CHECKED by the trunk (C in its top inf_rti_rank of 10
                                    #     after 'A is connected to '), the passing ones WRITTEN into the question pool as facts (a fifth held back)
    inf_rti_keep=0.1                #     share of scored records kept as premises (by trunk surprise + block association)
    inf_rti_n=600                   #     new 2+ bridge proposals checked per readout (most bridges first)
    inf_rti_rank=10                 #     the check: C ranked in the trunk's top N of C and 9 names of its class; 10 = readout only (13 Nov: the trunk's check is at
                                    #     chance on the GPU, AUC 0.512 / 0.491 at cg27a_rti visits 2 / 4, and backwards offline, 0.445; cg27a_rti itself uses 3)
    inf_rti_max=200                 #     inferences written per readout at most
    inf_rti_bridges=2               #     distinct bridge names an A-C proposal needs
    inf_rti_policy='surprise'       #     premise choice: surprise (trunk), both (surprise + block association), random
    inf_tgrad_reps=0                # 14 Nov readout: the temporal gradient split by each conclusion's trunk replay rows (consolidation or replay count?)
    bl_plain=0                      # 14 Nov BASELINES (platypus.baselines; README open question 1): 1 = the system's own protections OFF (dreams, Fisher-whitened
                                    #   Muon, current-batch KL, n-gram protection, reconstruction, conduit replay, write gates, the sleep layer): plain fine-tuning
    bl_ewc=0.0                      #   > 0: online EWC with this weight (diagonal empirical Fisher of bl_ewc_batches batches at each visit's end)
    bl_ewc_batches=8
    bl_er=0.0                       #   > 0: stored-example replay - every step adds bl_er x the loss on a stored batch of another slot (needs replay_buffer_batches)
    bl_adapter=0                    #   > 0: per-episode adapters of this rank, the trunk frozen after the first visit
    bl_ad_lr=0.003
    inf_rti_rows=0                  #   14 Nov RTI DOSE (MODEL CHANGE when > 0; cg27a_rcode2): this many rows of taught real-text inferences added to every question-row step
    inf_rti_conf_retype=0           #     kra23: a confirmed inference takes its confirming record's own clean wording and order (fewer conflicting answers under 'in')
    inf_rti_conf_docs=0             #     kra22: a tentative inference is confirmed only with relational records in this many distinct documents since its write (0/1 = off)
    inf_rti_nameshape=0             #     kra22: code writes skip pairs whose names contain digits, brackets or quotes (numbers, years, fragments)
    inf_rti_judge=0                 #     readout (kra23): SELF-SUPPORT JUDGE - own vs swapped subject log-prob margin, AUC right vs wrong
    inf_rti_audit=0                 #     readout (kra23): print 40 newly confirmed inferences with labels for a hand audit
    inf_rti_src=0                   #     readout (kra22): TRANSFER SOURCE - the prior control split by what a held-back inference shares with the trained ones
    inf_rti_rank_recall=0           #     readout: written inferences' answer ranked among 10 written answers (open-ended exact recall cannot see real names)
    inf_rti_rows_ref=0              #     > 0: weight the dose loss by rows / inf_rti_rows_ref, so each row pushes as hard as at that many rows (the loss is a mean over rows)
    inf_rti_nodecay=0               #   20 Nov kra15: 1 = the real-text inferences' dose rows are exempt from the question rows' visit decay (inf_distill_wake_decay)
    inf_rti_chain=0                 #   20 Nov kra16 CHAIN FORM (MODEL CHANGE when 1): code-written inferences keep their premises as text; the dose rows are also given after them; readout [REAL-TEXT INFERENCE IN CONTEXT]
    inf_rti_code=0                  #   14 Nov INFERENCE BY COMPRESSING THE FACT TABLE (MODEL CHANGE when on; cg27a_rcode): write the held-out pairs whose low-rank name codes agree most
    inf_rcode_k=128                 #     code dimensions (truncated SVD of the PPMI name x name record graph)
    inf_rcode_sel='code'            #     which pairs to write: 'code' (most similar codes), 'code+aa' (rank sum of the code and Adamic-Adar; cg27a_rcode3) or 'code+ra' (code and resource allocation, shared neighbours weighted 1/degree)
    inf_rcode_selreport=0           #     readout: labelled share of the top 100 / 200 / 400 under each selection rule
    inf_rcode_asym=0.0              #   14 Nov ASYMMETRY FILTER (MODEL CHANGE when > 0; cg27a_rasym): write only pairs with |log degree ratio| above this (one name clearly more specific)
    inf_kmem=0                      #   15 Nov KEYED MEMORY (readout; inference.kmem): a sparse key-to-key memory addressed by the subject's name code and a JEPA
                                    #     wording key, written from the question pool; recall in the test wording, paraphrase, two-hop, erase-retraction, persistence
    inf_kmem_n=128                  #     product keys n x n slots
    inf_kmem_rows=20                #     write rows per fact
    inf_kmem_replay=0.25            #     persistent memory: share of each write batch re-writing earlier facts
    inf_kmem_lr=0.05                #     memory values learning rate (Adam)
    inf_kmi=0                       #   15 Nov INTEGRATED KEYED MEMORY (MODEL CHANGE when on; cg27a_kmi): the question rows read a keyed memory (subject name x JEPA
                                    #     wording key x answer byte) where their answers are predicted - its logits ADDED to the trunk's - and it learns from them
                                    #     (trunk logits detached: the trunk's training unchanged); readout: the model's answers with vs without it
    inf_kmi_n=128                   #     product keys n x n slots
    inf_kmi_lr=0.02                 #     memory values learning rate (Adam; values are logit vectors)
    inf_kmi_gate=0                  #   15 Nov GATE (MODEL CHANGE when on; cg27a_kmg): the memory answers only where its address was written (the subject was
                                    #     written and half the read weight falls on written slots); elsewhere the trunk answers alone; readout: abstention
    inf_kmi_counter=0               #     readout: counter-write retraction of the WRONG inferences on a copy of the memory (oracle)
    inf_kmc=0                       #   15 Nov CONSOLIDATION THROUGH THE MEMORY (MODEL CHANGE when on; cg27a_kmc): written inferences teach the keyed memory at once but the
                                    #     TRUNK only once judged on later reading and kept (inf_rret's judge); flagged ones are counter-written OUT of the memory
                                    #     and never reach the trunk
    inf_kmc_mode='margin'           #     retraction: 'margin' (counter-write, cg27a_kmc) | 'byte' / 'wide' (only the retracted answer's bytes lowered in the slots it reads -
                                    #     the 8 read or the 64 of the product neighbourhood - recorded so it can be undone)
    inf_kmc_passes=8                #     byte edit: passes over the retracted rows until every answer byte is below -margin
    inf_kmc_steps=60                #     counter-write steps (32 retracted rows + 32 kept rows each)
    inf_kmc_margin=1.0              #     counter-write: the memory's support for a retracted answer pushed below -margin (nats per answer byte)
    inf_rret_sig='short+pmi'        #     the judge's signal ('rel+cc', 16 Nov: rank of the relational count + rank of the containment-aware typed confirmation; offline +0.02-0.05 AUC on the next tier, coverage 0.8-0.9): 'short+pmi' (cg27a_rret), 'docs' (documents stating the pair since the write; AUC 0.64) or 'rel'
                                    #     (15 Nov, cg27a_kmr: RELATIONAL records of the pair - linked by words, not lists; offline 0.697)
    inf_kmi_namekey='trunk'         #     the subject half of the address: 'trunk' (the trunk's name code, recomputed each readout) or 'hash' (byte 3-gram
                                    #     identity key, independent of the trunk: no drift, no crowding)
    inf_kma=0                       #   15 Nov ALL-TEXT ADDRESS (MODEL CHANGE when on; cg27a_kma): the memory's address computed at EVERY byte of any text from the trunk's
                                    #     own forward (middle block, in context; subject = latest completed capitalised run, hashed); the model reads it on all text (gated);
                                    #     it writes only on question rows' answer bytes; readout: PREQUENTIAL BITS WITH THE MEMORY
    inf_kmfb=0                      #   15 Nov READOUT: MEMORY FEEDBACK FROM READING (inference.kmem): real text read since the first writes grades each memory entry in use
                                    #     (bits the gated memory saves on the name after a written subject; confirm / contradict), AUC right vs wrong, coverage, selection
    inf_kmfb_n=4000                 #     spans per readout
    inf_rti_retype=0                # 16 Nov RETYPE ON CONFIRMATION: a kept inference that a later relational record states is rewritten in that record's wording
    inf_rti_adapt=0                 # 16 Nov ADAPTIVE BUDGET: the next write's size from the last judged batch (blocks of 100 by rank; stop at a block with
    inf_rti_adapt_stop=0.1          #   fewer than this share confirmed; one block past the last passing one)
    inf_rti_adapt_max=400           #   largest write
    inf_rti_clean=0                 #   16 Nov TYPED WORDING CLEANUP: 1 = the class-pair table ignores wordings that start or end with punctuation (') was')
                                    #   and order (memory, question rows, readouts). Offline held-out (tools/loop_sim.py BOTH-RETYPE): exact relations 0.30-0.33 ->
                                    #   0.54-0.64, the memory saves +1.05 / +1.72 vs +0.26 / +0.11 bits per 1,000 bytes in rounds 1-2
    inf_rti_comp=0                  # 16 Nov TYPED COMPOSITION: a table premise wordings (A-B, B-C) -> conclusion wording, learned from kept inferences a later
                                    #   relational record confirms, types new inferences where it can (else the class pair, inf_rti_typed). Offline: exact 0.40 vs
                                    #   0.365, bits +0.69 vs -0.12; the pairs it types right 0.83
    inf_rret_list2=0                # 16 Nov WIDER LIST FILTER for the judge and typing: one comma + 'and' / 'or' ('X , Y and Z') is a list too (offline +0.02-0.03 AUC;
                                    #   with the usefulness rule the kept memory 0.80-0.83 right against 0.73-0.77)
    inf_kmc_useful=0                # 16 Nov THE USEFULNESS KEEP RULE: an inference reaches the trunk only if judged and kept AND useful - the keyed memory saved  (2 = judge AND NOT HARMFUL: only those measured not useful are held back; 3 = judge AND (useful OR typed-confirmed), 17 Nov)
                                    #   bits on the inference's answer in later text naming its subject (the memory-feedback readout, inf_kmfb 1, measures it)
    inf_kmc_useful_thr=0.0          #     mean bits saved per span above which it is useful
    inf_kmc_useful_span=0           #     1: usefulness over the whole span after the subject (wording + name; offline: more kept, memory 0.80-0.83 right),
                                    #     0: on the second name only (offline: 6-13 kept a round, 0.89-1.00 right)
    inf_kmc_useful_open=0           #     16 Nov: 1 = usefulness (and the memory-feedback readout) read with the inference slots OPEN even under the gate rule
                                    #     (inf_kma_nori): a counterfactual 'would it have helped' - GPU kgk: with the rule, 5 inferences passed
    inf_kmc_useful_cum=0            #     16 Nov: 1 = the keep rule reads usefulness summed over every visit since the write (offline steadier: 0.81 / 0.78 vs 0.77 / 0.71)
    inf_kmc_keyread=0               # 16 Nov KEY-RETURNING MEMORY readout (route C): pointer table of answer names per slot; two-hop by key vs decoding
    inf_kmc_keyread_k=5             #   names carried from hop 1 to hop 2
    inf_kmc_compose=0               # 17 Nov THE COMPOSING BUILD: the key-returning memory writes two-hop conclusions 'A r2 C' to the inference ledger
    inf_kmc_compose_n=100           #   written per sleep (judged, kept and taught like any inference)
    inf_kmc_compose_src=3000        #   memory entries used as first hops
    inf_kmc_compose_rule='any'      #   17 Nov: which chains compose: 'any' (A r2 C, kcp), 'rules' (relational-module rules r1 o r2 -> r3), 'same' (r o r -> r), 'same+rules'
    inf_kmc_probe2=0                #   17 Nov READOUT (prediction-time): the two-hop probe questions answered through the key-returning memory's two reads
    inf_kmc_rulecomp=0              #   18 Nov READOUT, route A (prediction-time): composite-relation questions answered by two memory reads via the relational module's rule
    inf_kmc_rulecomp_k=5            #   route A: names carried from read 1 to read 2 (local kra3 visit 2: top 1 0.80 vs top 5 0.66)
    inf_kmc_rulecomp_write=0        #   18 Nov MODEL CHANGE: route A's composites (two memory reads, pool pointer table) are what the relational module writes
    inf_kmc_rulecomp_wthr=0.5       #   route A writes: minimum composite score
    inf_kmc_rulecomp_oracle_write=0 #   local only: allow route A writes with the ORACLE rule when none is learned (labelled)
    inf_kmc_rulecomp_norm=0         #   route A writes decode through the slot-normalised pool table (crowded slots count less)
    inf_kmc_rulecomp_wgate=0        #   route A writes only where the subject and the first read's top name are written subjects of the memory and that read is >= 0.5
    inf_kmc_rulecomp_reverify=0     #   route A writes re-verified every sleep with the gated two reads; those that fail are retracted (no longer taught)
    inf_kmc_rulecomp_gA=1           #   write gate parts: the subject is a written subject of the memory
    inf_kmc_rulecomp_gB=1           #   ... the first read's top name is a written subject
    inf_kmc_rulecomp_gd1=0.5        #   ... the first read's top name has at least this weight
    inf_kmc_rulecomp_decode=0       #   N > 0: ROUTE D readout on N composites - the trunk decodes B, then C, via the learned rule (store and memory off)
    inf_kmc_rulecomp_dwrite=0       #   18 Nov MODEL CHANGE (kra4): route D's two-step decoded composites are the relational module's writes (needs inf_kmc_rulecomp_write 1)
    inf_kmc_rulecomp_dwrite_n=150   #   route D writes: subjects asked per sleep
    inf_kmc_rulecomp_dgate=0        #   route D writes: abstain unless the decoded B has a RECORDED fact for the second relation (blocks a top-level name with no parent)
    inf_kmc_rulej=0                 #   18 Nov ROUTE J readout: operators per relation on the trunk's name codes fitted on recorded facts, composed latently via the learned rule
    inf_kmc_rulej_lam=0.1           #   route J: ridge
    inf_kmc_rulej_thr=0.05          #   route J: margin gate (nearest minus second-nearest name similarity)
    inf_kmc_rulej_write=0           #   18 Nov MODEL CHANGE: route J's gated composites are the relational module's writes
    inf_kmc_rulej_write_agree=0     #   26 Dec kra183 MODEL CHANGE: a route J write needs this many seeds of route J (the run's + more) to give the SAME composite
    inf_kmc_rulej_write_two=0       #   26 Dec kra183 MODEL CHANGE: a route J write only after it passed every gate in two consecutive sleeps (first pass: pending)
    inf_kmc_rulej_mlp=0             #   19 Nov route J: hidden size of a per-relation MLP predictor (InfoNCE over recorded names); 0 = the linear operator
    inf_kmc_rulej_mlp_steps=1500    #   route J MLP: training steps per relation
    inf_kmc_rulej_snap=0            #   route J: snap the bridge B to the nearest recorded name before the second hop
    inf_distill_chainform=0         #   19 Nov MODEL CHANGE: written composites taught and recalled in chain form 'A <relation> B > C.' (the bridge kept)
    inf_premises_subst=0            #   19 Nov readout: substitution reader on the benchmark records (N swaps of A per record; 0 off)
    inf_distill_chain_conf=0        #   19 Nov readout: made-up chains for novel subjects after chain-form teaching, and the trunk's confidence
    inf_rule_world_move=0.0         #   19 Nov kra9: share of held-back rule-world leaves that MOVE (a new 'X is a child of M2' planted in another domain)
    inf_kmc_rulej_recent=0          #   19 Nov kra9: route J fits each (subject, relation) on its MOST RECENTLY read answer only (belief revision by recency)
    inf_kmc_rulej_reverify=0        #   19 Nov kra9 MODEL CHANGE: every earlier route J write re-derived each sleep; kept, REWRITTEN (new answer and bridge) or retracted
    inf_premises_wording=0          #   19 Nov kra9 readout: self-trained wording reader (usefulness pseudo-labels) on the benchmark records
    inf_premises_states=0           #   19 Nov kra9 readout: the same reader on the trunk's own states (N pseudo-labelled records a class; 0 off)
    inf_nm_update_first=0           #   19 Nov kra11 FIX: the store's current object per (subject, relation) = the one introduced most recently (first sighting), seen 2+ times
    inf_kmc_rulej_allrec=0          #   19 Nov kra11: the composition routes (route J) read every recorded fact, the held-back control fifth too
    inf_kmc_rulej_obj='nce'         #   23 Nov kra44: route J predictor objective - 'nce' (InfoNCE over the recorded names) or 'cos' (NON-CONTRASTIVE: 1 - cosine to the answer's code)
    inf_kmc_rulej_cmpobj=0          #   23 Nov kra44 READOUT: route J refitted with the other objective (nce <-> cos) on the same targets
    inf_kmc_rulej_ens=0             #   23 Nov kra44 READOUT: route J refitted with this many seeds; ENSEMBLE CONTRADICTION (false vs unknown claims)
    inf_kmc_rulej_ens_bag=0         #   23 Nov kra45: the ensemble's seeds each fitted on a BOOTSTRAP resample of the recorded facts
    inf_rchain_selfwrite=0          #   24 Nov kra48 MODEL CHANGE: gated step-by-step answers on up to N untaught real-text chains written and taught as chains, re-derived each sleep
    inf_rchain_selfwrite_verify=0   #   24 Nov kra49: a self-written real-text chain only if both its links are recorded (the REM gate)
    inf_rchain_testfix=0            #   23 Nov kra45: the real-text TEST chain set frozen once it is full
    inf_rchain_gates=0              #   29 Dec kra199 READOUT: step-by-step answer gates compared (confidence, both links on record, either, both, learned on taught chains)
    inf_rchain_beam=0               #   29 Dec kra199 READOUT: K > 1 = the marginal over up to K bridges (the trunk's own + the record store's containers of A)
    inf_rchain_selfwrite_gate=''    #   29 Dec kra200: the gate for self-written chains (beliefs): '' confidence (+ records under _verify) | record | confirmed (kra201: both links recorded twice) | either | learned (kra199's gate fitted on taught chains)
    inf_cons_gate=0                 #   29 Dec kra200 MODEL CHANGE: 1 = the trunk's conclusion replay takes only conclusions whose premises each have >= inf_cons_gate_k live read sentences (2 = report only)
    inf_cons_gate_k=2               #     kra200: independent statements needed per premise
    inf_cons_gate_rule='count'      #   30 Dec kra202: 'uncontested' = a premise stated once also passes when no competing object of a single-valued relation is read
    inf_gpu_census=0                #   30 Dec kra202 READOUT: every live CUDA tensor by shape at each visit end, before and after a full garbage collection
    mem_gc=0                        #   30 Dec kra202: a full garbage collection and cache release at the start of each visit (before its teachers are built)
    inf_grad_harm=0                 #   29 Dec kra200 MODEL CHANGE: an old domain's FiLM code and private n-grams are reset to zero when switching them off lowers its held-out bits (unreported batches) by > inf_grad_harm_m
    inf_grad_harm_m=0.01            #     kra200: bits per byte the reset must save
    inf_grad_harm_n=8               #     kra200: batches measured per domain
    inf_distill_read_varset_contrast=0.0   #   29 Dec kra200 MODEL CHANGE: on variation-set rows the asked subject's answer must beat the other fresh name at their first differing byte (softplus), this weight
    inf_rule_steps=0                #   23 Nov kra45 READOUT: STEP BY STEP on the rule world (learned rule plans, trunk answers each hop, gate)
    inf_kmc_rulej_ens_gate=0        #   23 Nov kra46 READOUT: CONTRADICTED = margin gate passes AND seeds agree on another answer; UNKNOWN = gate fails
    inf_rule_steps_gtype=0          #   23 Nov kra47: the step-by-step gate calibrated per question type
    inf_rule_steps_oracle=0         #   23 Nov: LOCAL CHECKS ONLY - the oracle rule when none is learned, so the step-by-step code paths run
    inf_rule_steps_gforce=0         #   23 Nov: LOCAL CHECKS ONLY - the step-by-step gate open
    inf_rule_steps_selfcal=0        #   24 Nov kra49: the step gate rises above the confidence of every step write retracted on contradiction
    inf_jmem=0                      #   24 Nov kra50: the keyed-memory JEPA as a PARALLEL memory (readout only; platypus/inference/jmem.py)
    inf_jmem_steps=1500             #   its training steps per sleep
    inf_jmem_dim=192
    inf_jmem_layers=3
    inf_jmem_lr=0.001
    inf_kmc_rulej_zema=0.0          #   24 Nov kra51: route J's name codes smoothed with their codes from earlier sleeps (weight of the old code)
    inf_kmc_rulej_reverify_hyst=0   #   24 Nov kra51: a route J write retracted / rewritten only after failing re-derivation at two successive sleeps
    inf_jmem_dream=0                #   24 Nov kra52: the JEPA memory replays earlier domains' premises from its own recall (dream replay)
    inf_jmem_dream_min=0.9          #   24 Nov kra52: dream replay only once the memory's one-hop recall on what it read is at least this (else the read text)
    inf_jmem_dream_gate=0           #   24 Nov kra53: dream only the recalls above the memory's own one-hop gate (25% quantile of its right recalls' margins), not all-or-nothing at dream_min
    inf_jmem_answer=0               #   24 Nov kra53: CROSS-CHECK readout - its gated two-hop answers on held-back composites vs route J; COMBINED route J / step / JEPA
    inf_jmem_write=0                #   24 Nov kra53 MODEL CHANGE: its gated answers WRITTEN where route J and step by step abstain; re-derived each sleep; retracted on contradiction
    inf_jmem_wprec=0.9              #   24 Nov kra53: its write / answer gate = the lowest margin at which its planted-composite answers are >= this precise (10+); else closed
    inf_jmem_dprec=0.95             #   24 Nov kra53: its dream gate = the lowest margin at which its recalls of read premises are >= this precise (20+); else the read text
    inf_jmem_write_agree=0          #   24 Nov kra54: a JEPA write only where the trunk's (ungated) step-by-step answer is the same (kra53 GPU visit 4: JEPA writes alone 0.69 right)
    inf_jmem_write_hyst=0           #   24 Nov kra54: a JEPA write dropped on re-derivation only after failing at two successive sleeps
    inf_jmem_heldmax=400            #   24 Nov kra54: held-back composites the JEPA memory answers each sleep (cross-check, writes, route J protection)
    inf_kmc_rulej_jprotect=0        #   24 Nov kra54 MODEL CHANGE: a route J write that fails re-derivation is KEPT while the JEPA memory still answers the same (kra52: drift retracted right writes)
    inf_rule_steps_write_hyst=0     #   24 Nov kra54: a step-by-step write dropped on re-derivation only after failing at two successive sleeps (kra52 v10: all 96 dropped at once)
    inf_mquake_readout=0            #   25 Nov kra55 READOUTS: MQuAKE-style edit propagation (two-hop answers of every route through an EDITED premise: NEW vs stale) and facts known per fact read
    inf_jmem_moves=0                #   25 Nov kra56 MODEL CHANGE: the JEPA memory trains on an EDITED premise (moved leaf) once read, in place of the old one (kra55 local: it never saw edits)
    inf_jmem_edit_override=0        #   25 Nov kra57 MODEL CHANGE: where the JEPA memory replaced a subject's first-hop premise (an edit read), its gated two-hop answer is written without the trunk's agreement and retracts contradicting route J / step writes (kra56 GPU visit 4: combined NEW 0.00, stale 0.38 from route J; memory NEW 0.19 / 0.60, stale 0.00)
    inf_jmem_edit_retract=0         #   25 Nov kra58 MODEL CHANGE (with inf_jmem_edit_override): every written composite of a subject whose first-hop premise the JEPA memory replaced is RETRACTED and the subject abstains until a grounded override answer (kra57 v3 GPU visit 3: guesses blocked, route J's stale composites 0.50)
    inf_jmem_write_grounded=0       #   25 Nov kra59 MODEL CHANGE: a JEPA memory two-hop answer whose two hops match premises the memory READ is written at its looser gate without the trunk's step-by-step agreement (kra56 GPU: the agreement rule kept JEPA at ~3% of writes while it answers ~25% at 0.82-0.86)
    inf_jmem_edit_nogate=0          #   25 Nov kra60 MODEL CHANGE (with inf_jmem_edit_override): an edit override answer whose two hops match premises the memory read is written below the memory's gate (kra58 GPU visit 4: 8 of 13 blocked candidates were below the gate)
    inf_jmem_gate_rj=0              #   25 Nov kra60 MODEL CHANGE: the JEPA memory's write / answer gate also calibrated (precision inf_jmem_wprec) on held-back composites route J answers above its gate (kra57 v3 GPU: the planted-only gate fell to 0.003 and the memory's share to 0.71 right by visit 6)
    inf_kmc_rulej_hop1_rec=0        #   25 Nov kra61 MODEL CHANGE: route J's first hop is the reader's recorded (most recent) answer where one exists, the second hop from that bridge's code (kra58-59 GPU: after an edit the reader recorded the new premise 0.40-0.50 but route J's composite was NEW 0.00)
    inf_mquake=0                    #   26 Nov MQuAKE PORT (inference/mquake.py; MODEL CHANGE when > 0): N real multi-hop edit cases of MQuAKE-CF-3k-v2 planted in the read text (world facts in
                                    #     the case's domain, its edits in a later one) and READOUTS: the trunk's step-by-step multi-hop answers (NEW vs stale) and the JEPA memory's own hops
    inf_mquake_path=''              #     the MQuAKE-CF-3k-v2.json file; empty = downloaded once from GitHub into PILE_CACHE
    inf_mquake_k=3                  #     frames each fact is planted in (its cloze alone, 'Records show that ...', ...)
    inf_mquake_rep=1                #     copies of each frame
    inf_mquake_eval=200             #     cases read out at most
    inf_mquake_jsep=0               #   27 Nov kra62c: the MQuAKE facts in their own JEPA memory instance (not the rule-world one); its readout gated by its own one-hop recall
    inf_mquake_jsteps=0             #     that memory's steps a sleep (0 = inf_jmem_steps)
    inf_jmem_src='planted'          #   27 Nov kra62d: what the JEPA memory learns the rule world from: 'planted' (the harness's planted premises, as before), 'reader' (every fact the
                                    #     reader recorded, old and new values) or 'reader_recent' (per subject and relation, the record from the most recently visited domain)
    inf_jmem_src_debug=0            #   28 Nov: print a few of the reader-sourced items and the memory's answers on them (readout only)
    inf_jmem_min_items=0            #   28 Nov kra62d: the JEPA memory is not trained in a sleep with fewer premise sentences than this (0 = always trained)
    inf_jmem_min_rule=0             #   28 Nov kra62e: nor with fewer RULE-WORLD premises than this (0 = no condition)
    inf_jmem_recency=0              #   28 Nov kra62e: with the reader's records, extra replay copies for premises read in later-visited domains (weight 1 + this x visit rank / last rank)
    inf_jmem_dream_seen=0           #   28 Nov kra62f: with the reader's records, dream only premises the memory has already trained on (a new record - an edit's new value - is trained from its text)
    inf_jmem_edit_detect=0          #   28 Nov kra62f: edits detected from the reader's records (two answers for one subject and relation; the newest current) feed the edit override and retraction; 2 (kra62g fix) = from the store's evidence record, every object read, the newest introduced current; 3 (kra62h) = a history of the reader's record across sleeps; 4 (kra62i) = + a newer object in the store (seen once) joins the history; 5 (kra62l) = + the history seeded from the store's evidence record
    inf_jmem_delta=0                #   28 Nov kra62g: a delta-rule edit memory (readout only) written once in reading order with the store's rule-world records
    inf_jmem_edit_delta=0           #   28 Nov kra62h: for EDITED subjects the edit override takes its two hops from the delta-rule memory (needs inf_jmem_delta), still grounded in the read premises
    inf_jmem_edit_evid=0            #   28 Nov kra62l READOUT: for moved facts, are the new and old sentences STORED (any wording) and RECORDED in the evidence record?
    inf_units_sticky=0              #   29 Nov kra62l MODEL CHANGE: a word once recorded as a fact's argument stays an entity (past the rarity limit inf_df)
    inf_bytes_refresh=1500          #   1 Dec kra66-B (inf_units_mode='bytes', inference.bytenames): BYTE NAMES - the lexicon is relearned at a sleep once this many
                                    #     sentences have been read since the last one (lower-cased, spaces removed); a name = a run of 1-3 rare units, a fact = a
                                    #     clause's two rarest names with the 1-40 bytes between them as the relation; no capital letter, space or word rule
    inf_bytes_common=300            #   1 Dec kra66-B: units found in the most sentences that never form a name
    inf_bytes_iters=6               #   1 Dec kra66-B: hard-EM iterations of the lexicon
    inf_bytes_sep=0.75              #   1 Dec kra66-B: a byte is a learned separator when it is >= 0.4% of bytes and sits at a unit edge this often
    inf_bytes_sep_keep=0.6          #   1 Dec kra66-B: a separator learned before stays one while its edge rate is at least this (hysteresis)
    inf_bytes_sep_mdl=0             #   5 Dec kra76: separators chosen by description length (any content) instead of edge rates
    inf_bytes_sep_mdl_n=6000
    inf_bytes_sep_guard=0           #   17 Dec kra147: refuse a learned separator (but the commonest) whose stripped tokens are not read on their own ('Anbelzo' -> 'nbelzo')
    inf_bytes_burst=0               #   5 Dec kra78: a rare token is a name only if BURSTY (Katz, over episodes of the sentences read) at least this (1.5)
    inf_bytes_bprobe=0              #   6 Dec kra79: readout - word boundaries from the trunk's states on space-free text (self-taught probe); rule-world facts read without spaces
    inf_bytes_av=0                  #   6 Dec kra80: readout - FAMILIAR CHUNKS by accessor variety + the boundary probe outside them; rule-world facts parsed on space-free text
    inf_bytes_av_cmin=20            #     a chunk is read at least this often
    inf_bytes_av_minl=6             #     and is at least this many bytes long
    inf_bytes_av_amin=5             #     with at least this many different bytes before and after it
    inf_bytes_av_hmin=2.0           #     (the entropy version: at least this many bits of neighbour entropy on each side)
    inf_bytes_av_segmin=0           #     kra81: a stretch between familiar chunks read whole at least this often is not cut inside (0 = off)
    inf_bytes_bprobe_n=600
    inf_bytes_bprobe_slot=0
    inf_bytes_bprobe_side_steps=1500  #   6 Dec kra79b: steps a sleep for the reader's own byte LM on space-free sentences
    inf_bytes_burst_readout=0       #   5 Dec kra78: 1 = burstiness measured and the refusals counted, but NOT applied
    inf_bytes_burst_ep=40           #   5 Dec kra78: sentences an episode
    inf_bytes_first=1000            #   1 Dec kra66-B: the first lexicon is learned during the first reading once this many sentences are held
    inf_mquake_nl=0                 #   28 Nov kra62f: the MQuAKE memory learns the cloze sentences read with old values KEPT (recency-weighted) and is asked hop by hop by cloze wording
    inf_wordfree=0                  #   28 Nov kra62e WORD-FREE READOUT (inference/wordfree.py; readout only): each sleep, units found in the stored sentences with the spaces removed
                                    #     (edge units + an MDL lexicon), scored against the removed spaces and runs of capitalised words
    inf_wordfree_n=6000             #     the most recent stored sentences read
    inf_wordfree_every=1            #     every N visits
    inf_wordfree_spell=4.0          #     bits a byte to spell a lexicon unit
    inf_wordfree_bigram=0           #   28 Nov kra62j: the word-free readout also re-cuts with unit-PAIR costs (hard EM, bigram Viterbi)
    inf_wordfree_router=0           #   28 Nov kra62j: H-Net's router on the trunk's own states, trained on the learned cut; scored as stored and with every non-letter byte deleted
    inf_wordfree_router_n=1500      #   sentences for the router readout (the newest)
    inf_wordfree_router_steps=3000  #   its training steps
    inf_wordfree_router_white=0     #   29 Nov kra62l: the router readout on centred, standardised trunk states (the trunk's states are nearly collapsed)
    inf_wordfree_chunks=0           #   29 Nov kra62n: word-free readout of NAME CHUNKS (runs of 2-4 learned units that recur, local test 12m)
    inf_wordfree_router_aug=0       #   29 Nov kra62n: an MLP router on [h_t-1, h_t, h_t+1] trained also on the non-letter-deleted text (local test 11r)
    inf_wordfree_reader=0           #   29 Nov kra62o: READOUT - the reader's base scheme on learned units (and name chunks) against the same reading on words
    inf_wordfree_levels=0           #   29 Nov kra64: READOUT - a fast (next-state error) and a slow (state change across ~8 bytes) level on the trunk's states, inside names and at their edges
    inf_wordfree_reltype=0          #   29 Nov kra64: READOUT - relation types from the trunk's states between the arguments of word-read records (k-means vs the relation phrase)
    inf_edit_consol=0               #   29 Nov kra65: READOUT - the trunk alone on true edits' composites, by whether the override's new conclusion is taught, held back or not written
    inf_jmem_edit_delta_gate=0.0    #   29 Nov kra62n: the edit override's delta-memory hops only where both hops' margin is above this quantile of all one-hop margins (local 11s)
    inf_jmem_warm=0                 #   24 Nov kra51: the JEPA memory's learning-rate warm-up steps
    inf_rule_world_movek=0          #   24 Nov kra52: a moved leaf's new premise planted as often as an ordinary premise (else once)  (2 = kra53: in every premise wording and the arrow frame, exactly as an ordinary premise)
    inf_rule_steps_write=0          #   23 Nov kra47 MODEL CHANGE: gated step-by-step answers written where route J abstained, re-derived each sleep
    inf_kmc_rulej_retract_contra=0  #   23 Nov kra47 MODEL CHANGE: step-by-step writes retracted when route J (gate + seeds) contradicts them
    inf_kmc_rulej_stepwins=0        #   7 Dec kra88 (MODEL CHANGE when 1): a route J write is retracted where the trunk's GATED step by step answers otherwise
    inf_kmc_rulej_retract_both=0    #   7 Dec kra86 (MODEL CHANGE when 1): a step write is retracted on route J's contradiction only if the step-by-step route no longer derives it either
    inf_kmc_rulej_search=0          #   23 Nov kra44 READOUT: LATENT PROGRAM SEARCH over route J's operators from each composite's recorded examples
    inf_kmc_rulej_adopt=0           #   2 Dec kra69: 1 = rules found by route J's latent program search (composite relations of the rule world) are ADOPTED as rules for writes and step-by-step answers; 2 = every relation with 5+ recorded facts searched (no oracle list)
    inf_kmc_rulej_adopt_min=0.8     #   2 Dec kra69: the adopted program must be right on at least this share of the composite's recorded examples (local checks: lower, to exercise the path)
    inf_rti_tentative=0             #   19 Nov kra12 MODEL CHANGE: real-text inferences written TENTATIVE; taught and in the memory only once a later relational record confirms them
    inf_rti_fadefix=1               #   9 Dec kra93 FIX: a pair confirmed this pass is no longer also counted tentative or faded (the fade 'elif' bound to the re-word 'if'); 0 = old path
    inf_rti_fade=4                  #   19 Nov kra12: visits after which an unconfirmed tentative inference fades (removed; never taught against)
    inf_rti_conf_min=1              #   19 Nov kra12: relational records of the pair since the write needed to confirm
    inf_rti_conf_rated=0            #   20 Nov kra17 (MODEL CHANGE when 1): only a record the seeded reader puts in its top half confirms a tentative inference
    inf_rti_reader=0                #   7 Dec kra86 BUG FIX (MODEL CHANGE when 1): train the seeded reader whenever rated confirmation or the reader graph needs it (was: only under inf_premises_wording)
    inf_rti_hedge=0                 #   7 Dec kra87 (MODEL CHANGE when 1): real-text inferences taught AS INFERENCES ('A probably r C'), never as read facts; readout [HEDGED INFERENCES]
    inf_rti_hedge_ul=0              #   7 Dec kra87 (MODEL CHANGE when 1): + unlikelihood rows for each taught hedged inference under the plain wording
    inf_rti_conf_q=0.5              #   21 Nov kra21: the reader-score quantile a confirming record must reach (0.5 = top half, kra17; 0.75 = top quarter: offline right 0.708 -> 0.765, right kept 0.33 -> 0.23 of the right writes)
    inf_rti_reconf=0                #   21 Nov kra21 RE-CONFIRMATION (MODEL CHANGE when > 0): a confirmed inference with no relational record of its pair in the documents read since its
                                    #     confirmation, this many visits on, is RETRACTED (no longer taught; unlikelihood rows with inf_rret). Offline tools/retract_min.py: removes 0.35-0.38 of the wrong, 0.19 of the right
    inf_premises_wide=0             #   19 Nov kra13: wider distant records - same sentence 13-30 words apart, next sentence, pronoun-led sentences (length field 13+)
    inf_rcode_reader=0.0            #   19 Nov kra13 MODEL CHANGE: the compressed fact table's graph from the wording reader's top share of records (0 = all records)
    inf_premises_knowledge=0        #   19 Nov kra13: the wording reader also taught by every record of a confirmed real-text inference
    inf_premises_reverb=0           #   19 Nov kra13: ReVerb relation phrases (used with N+ distinct pairs) as extra reader positives (0 off; needs spaCy)
    inf_premises_mi=0               #   19 Nov kra13: multi-instance rounds for the wording reader (a positive pair keeps its best-scored mention)
    inf_premises_seed=0             #   20 Nov kra14: SEEDED READER - n labelled records (own-document labels) of documents read replace the label-free teacher
    inf_premises_seed_ctx=0         #   20 Nov kra14: the seeded reader also sees 3 words of context each side of the pair
    inf_premises_e2e=0              #   19 Nov kra11 readout: END-TO-END real text - the reader's kept slice (wording, usefulness, parser) composed A-C through shared names, scored on gold
    inf_premises_parse=0            #   19 Nov kra10 readout: the same reader on spaCy dependency paths (N pseudo-labelled records a class; 0 off; needs en_core_web_sm)
    inf_kmc_rulecomp_decode_e=30    #   route E readout (with route D): composites decoded with the integrated memory's learned values
    inf_kmc_rulecomp_clarify=0      #   readout: what route A uses (shuffled-table and plain-dictionary controls)
    inf_rti_typed=0                 # 16 Nov TYPED WRITES: a written inference is 'head <wording> tail' (the store's commonest relational wording for its class
                                    #   pair, head = the more specific name) instead of 'A is connected to C'; identity, judge and retraction unchanged
    inf_ku=0                        # 16 Nov KEYED CONTINUATION UNITS (inference.kunits): NAME, DATE, NUMBER keys with continuation memories from the text
                                    #   read, mixed with the trunk by a learned gate at prediction time (trunk training untouched); readout [KEYED UNITS]
    inf_ku_fill=8000000             #     bytes of each visited domain's training text stored per visit
    inf_ku_cap=32                   #     continuations kept per key (the most recent)
    inf_ku_lr=0.05                  #     the gate's online learning rate
    inf_ku_word=0                   # 16 Nov GENERIC WORD UNITS (readout): every word end keyed by its last 1-2 words; [GENERIC KEYED UNITS] vs the hand units
    inf_ku_word_fill=2000000        #   bytes of each visited domain's text stored for the word units
    inf_ku_word_cap=16              #   continuations kept per word key
    inf_kma_nori=0                  # 16 Nov THE GATE RULE: on ordinary text the all-text memory stays shut where the read weight lies mostly (0.5+) on the
                                    #   untyped written inferences' slots (questions still read them). GPU cg27a_kmr readout: Wikipedia +0.0035 / +0.0054
                                    #   -> +0.0002 / +0.0004 bits per byte at visits 3 / 4
    inf_smf=0                       # 16 Nov SPARSE MEMORY CONSOLIDATION IN THE TRUNK (inference.smf): a product-key memory layer beside the middle block's MLP,
                                    #   learning from text for the first inf_smf_pre visits, then written ONLY by the question rows (with inf_distill_wake_params
                                    #   'smem'), only at the inf_smf_t slots with the highest TF-IDF where their answers are predicted (Lin et al. 2025)
    inf_smf_n=256                   #     n x n value slots
    inf_smf_blk=-1                  #     the block it sits beside (-1 = the middle block)
    inf_smf_clip=0.0                #     > 0: written rows capped at this x the 99th percentile norm of the text-trained rows
    inf_smf_k=16                    #     slots read per byte
    inf_smf_dk=64                   #     half-query width
    inf_smf_pre=1                   #     visits in which the layer learns from text (then frozen for text)
    inf_smf_t=1024                  #     slots the question rows may change per step
    inf_smf_lr=0.01                 #     row-wise Adam lr of the question rows' writes
    inf_smf_klr=1.0                 #     keys / query lr = cfg.lr x this (text phase)
    inf_smf_vlr=10.0                #     value rows lr = cfg.lr x this (text phase)
    inf_rtype=0                     #   15 Nov READOUT: RELATION TYPES FROM THE TRUNK every 2 visits (inference.reltype): k-means types of the trunk's pooled states over the
                                    #     premises records, rules over them, scored against Wikidata (evaluation only); the factorial's additivity on this trunk
    inf_rtype_n=60000               #     records represented
    inf_rtype_k=64                  #     types
    inf_kmi_gatew=0.5               #     the gate: share of the read weight that must lie on written slots
    inf_kmi_train=1                 #     0 = CONTROL: every memory computation as usual but its values never move (the bits question: kmi / kmg vs kmem)
    inf_rcode_hold=0.1             #     share of distant documents held out (their pairs are the candidates; no record states a candidate)
    inf_mdl_keep=0                  #   9 Dec kra92 MODEL CHANGE when on (inference.mdlkeep; needs inf_rret and inf_rti_tentative): a tentative inference is kept (taught) only if the trunk
                                    #     plus the link codes the text read since its write in more than the storage cost fewer bits, fades if it costs more; replaces the relational-record confirmation
    inf_mdl_n=6000                  #     record spans measured per judgement (sampled)
    inf_mdl_cost=0.0                #     bits to store a link; 0 = 2 log2 (names in the store)
    inf_mdl_null=0                  #   9 Dec kra93: the compression keep rule also needs the saving to beat a frequency-matched null link (each partner swapped
                                    #     for a name of the same store frequency); offline within the written set AUC 0.575 -> 0.674
    inf_rret=0                      #   14 Nov RETRACTION (MODEL CHANGE when on; cg27a_rret): at the next premises readout each written inference is judged by what the store
                                    #     read since (records stating the pair with 3 or fewer words between the names, and the pair's document PMI; rank sum); the least
                                    #     confirmed inf_rret_q are flagged, and flagged TAUGHT ones are retracted (no longer taught; unlikelihood rows) unless held as control
    inf_rret_q=0.2                  #     share of each judged batch flagged (offline: wrong among the bottom 20% 0.88 / 0.93 at base 0.63 / 0.59; likelihood ratio 4-8)
    inf_rret_ctl=0.5                #     share of flagged taught inferences KEPT as control (still taught), by their own hash
    inf_rret_w=0.1                  #     weight of the unlikelihood loss on retracted inferences' answer bytes (offline: 0.1 unlearns without harming bystanders)
    inf_rret_rows=8                 #     unlikelihood rows a question-row step
    inf_rti_confirm=0               #   14 Nov PREDICT, THEN CONFIRM (MODEL CHANGE when on; cg27a_rtc): inferences are held as predictions and written only when a later document
                                    #     states A and C together in a relational wording; the confirming sentence joins the real-text replay (needs inf_rti_evidence 1)
    inf_rtc_pend_max=400000         #     pending predictions kept
    inf_rtc_unpred=100              #     readout control a visit: new relational facts no prediction anticipated, read and never taught
    inf_rti_evidence=0              #   13 Nov EVIDENCE REPLAY (MODEL CHANGE when on): the premise statements of written inferences join the real-text replay pool
    inf_rti_novel=0                 #     NOVELTY (A and C never together in anything the trunk reads: benchmark documents, replayed spans): 1 = write only those, 2 = tag and report apart
    inf_rti_ctl=0.0                 #     held-back share of written inferences by their own hash (0 = the question pool's fifth)
    inf_rti_belief=0                #   28 Dec kra193 READOUT: real-text inferences answered from the compressed fact table (latent traces) behind a label-free cut calibrated on own records
    inf_rti_belief_prec=0.5         #     the cut: precision against the reader's own relational records of held-out documents
    inf_rti_belief_n=400            #     subjects per group
    inf_rti_belief_nullq=0.0        #   kra194: > 0 = the cut is this quantile of the null subjects' best energies (label-free), replacing the own-record cut
    inf_rti_belief_cand=0           #   28 Dec kra196 READOUT: the belief path asked among co-occurring unrecorded names, on record if read elsewhere, else ranked by resource allocation
    inf_rti_loop=0                  #   29 Dec kra197 READOUT (with inf_rti_belief): THE CLOSED LOOP on the store's own reading - tentative tier, fact tiers on independent evidence
                                    #     (+ two-hop agreement), self-trained ranker, diversity readouts and a label-free diversity guard; nothing written or taught
    inf_rti_loop_sleeps=5           #     kra197: sleeps the documents read so far are split into (reading order)
    inf_rti_loop_promote=1000       #     kra197: promotions to the second fact tier per sleep at most (the rest wait)
    inf_rti_loop_max=400000         #     kra197: proposals scored at most (a document sample beyond it; evidence still counts every document read)
    inf_rti_loop_mdl=0              #   29 Dec kra199 READOUT: MDL tiers in the loop (tier 2 = causal MDL gain above a threshold fixed at the first sleep; tier 3 = also two-hop above its fixed threshold) and a true NO LEARNING arm
    inf_mdl_ledger=0                #   28 Dec kra194 READOUT (with inf_preq): the prequential code rate visit by visit, the old domains' held-out rate, and the links kept as beliefs
    inf_distill_refuse=0.0          #   12 Nov REFUSAL ROWS: share f in (0, 1) of each slot's question pool made of questions about FRESH names never read
                                    #     (taught wordings) answered with the refusal word 'unknown' (after R-Tuning); 0 = off
    inf_distill_bench_recall=1      #   12 Nov READOUT (with inf_bench): REAL-TEXT RECALL from the weights of benchmark relations in documents read
    inf_distill_rtx=0               #   12 Nov REAL-TEXT REPLAY (with inf_bench): N > 0 = N sentences of HALF the benchmark documents read (hash; the other half
                                    #     is the control) replayed with each question-row step; REAL-TEXT RECALL then splits replayed vs control documents
    inf_distill_rtx_align=1         #     1 = + alignment of views cut from those sentences (needs inf_distill_align > 0): no labels, no templates
    inf_preq=0                      #   13 Nov READOUT: PREQUENTIAL BITS - held-out text of the domains read and of the NEXT domain, weights only: bits on all
                                    #     bytes, on names the store knows, on names it does not (does sleep's material predict unseen text?)
    inf_store_link=0                #   13 Nov STORE LINKING (ONE MODEL CHANGE): 1 = each sleep, mentions in the sentences stored since the last one are
                                    #     linked to an earlier name in the 5 sentences before (letters: last word(s) or initials; COMPRESSION: the trunk
                                    #     saves >= inf_store_link_bits on the mention given the earlier name's sentence); records ALSO kept with the linked
                                    #     names in the fast channel's evidence record (originals stay)
    inf_store_link_bits=3.0         #     minimum compression gain (bits) for a link where letters cannot decide
    inf_store_link_n=4000           #     compression candidate pairs per sleep (x2 sequences)
    inf_distill_rtx_slot=-1         #   13 Nov: the slot benchmark sentences are replayed AND asked through: -1 = the document's assigned domain (cg27a_rtxt:
                                    #     Gutenberg's slot replayed 53 Wikipedia documents, forgetting +0.224); k = always domain k's slot (1 = Wikipedia)
    inf_distill_rtx_title=0         #   13 Nov TITLE FOR PRONOUN: 1 = replayed real sentences opening with He/She/It/They (His/Her/Its/Their) are replayed
                                    #     with the document's title in place of the pronoun ('Title's' for possessives); fair tests: TEMPLATE recall and
                                    #     STORAGE of the original sentence in [REAL-TEXT RECALL, DIAGNOSTICS], pronoun-led group (own-frame asks the replayed form)
    inf_distill_rtx_space=0.0       #   12 Nov REPLAY BY STORAGE CHECK: alpha > 0 = replay probability ~ the trunk's own loss on each replayed sentence
                                    #     (clipped to q10-q90) ** alpha, re-measured before each visit: sentences already predicted are replayed less
    inf_distill_forms=7             #   12 Nov: number of self-written question wordings (7 = the original set; up to 21 = + 14 more, none a test wording)
    inf_distill_forms_conc=0        #   17 Nov: >0 = conclusions (not facts) taught in only the first N wordings (kcs: 21 for all; kgk's conclusions recalled 0.36 with 7)
    inf_distill_replay=0            #   12 Nov SOURCE REPLAY: N > 0 = N stored source sentences of pool facts (and of the control fifth: read, never asked) replayed
                                    #   as plain text (next-byte loss) with every question-row step - storage by repeated reading (GPU cg27a_align: the trunk
                                    #   completed only 0.08 of control facts' own sentences vs 0.47 taught)
    inf_distill_replay_w=1.0        #     weight of the replay loss (relative to the question rows)
    inf_distill_replay_ctl=1        #     1 = the control fifth's sentences are replayed too (0 = taught facts only)
    inf_distill_replay_space=0      #   12 Nov SPACED REPLAY: N > 1 = a fact whose own source sentence the trunk already completes has its replay interval
                                    #     doubled at each sleep up to N (sampled 1/interval as often); a fact it fails resets to 1 (cg27a_replay: 0.91 of taught
                                    #     facts stored by visit 9 while Gutenberg's shared-trunk reliance rose to 0.36)
    inf_distill_wake_spaced_conc=0  #   11 Nov: 0 = spaced rehearsal spaces FACTS only (conclusions always rehearsed: their taught-wording check passes through the closed-form edits); 1 = conclusions too
    inf_distill_wake_selfkl=0       #   11 Nov: 1 = facts answered in a taught wording held by KL to their own answer at that sleep, not cross-entropy
    inf_distill_wake_hint=0         #   11 Nov: 1 = HINTED SELF-DISTILLATION instead of question rows: KL(trunk + name memory || trunk) on stored real
                                    #   sentences naming taught subjects, at the positions the memory changes (after arXiv 2610.05200)
    inf_gate_theta=0.0              #   11 Nov RHYTHM GATES (inference.distill): >0 = THETA phase gate, mean consolidation phase length in steps
    inf_gate_theta_jitter=1         #     1 = stochastic phase lengths (exponential), 0 = fixed (control)
    inf_gate_theta_cap=0.0          #     >0 = stochastic phase lengths capped at this x the mean (no visit without replay in long phases)
    inf_gate_beta=0.0               #   >0 = BETA drift brake strength s: question weight x min(1, (ref / dream-KL ema)^s)
    inf_gate_beta_ref=1.0           #     ref = previous visit's median dream KL x this
    inf_distill_spindle=0           #   1 = SPINDLE coupling: question rows only inside the sleep's repair replay burst (needs inf_distill_repair)
    inf_jx_rag=1                    # 11 Nov (with inf_jx): RETRIEVAL-AUGMENTED ANSWERS readout / answer mode - one JEPA-ranked stored sentence naming A before the question, cited
    inf_eval_chunk=128              # 11 Nov: >0 = probe evaluation's beam search and name scoring run in chunks of this many rows (0 = one pass; GPU: 128)
    inf_sleep_phase_free=1          # 11 Nov: 1 = release the CUDA cache after each timed sleep phase (with inf_sleep_phases)
    inf_gauss_drift=1               # 11 Nov READOUT: Gaussian (mean, covariance) drift of each layer's states on fixed stored sentences, sleep to sleep
    inf_distill_brake=0.01          #   distillation: rolled back if the visited or the old domains' BPC rises by more than this
    pu_cons_steps=0                 # cg19 (1) PRIVATE-INTO-SHARED CONSOLIDATION after every closed-loop visit: this many offline steps in which a
                                    #   FROZEN copy of the model (the visit's private units ON) teaches the SHARED block weights to reproduce it with
                                    #   that domain's private units OFF, on the visit's VERIFIED windows (the NREM reservoir; needs nrem_res > 0)
    pu_cons_lr=0.3                  #   lr multiplier (plain Adam over the blocks' shared weights, fresh per phase)
    pu_cons_rows=16                 #   rows per step
    pu_cons_anchor=0.25             #   share of rows from OLD domains' kept verified windows, taught to keep the frozen copy's output (interleaving)
    pu_cons_retire=0.25             # cg19 (3) TRACE-LEVEL RETIREMENT: a window is retired (not kept) once its KL with the private units off falls below
                                    #   this share of its value at the phase start (the shared weights reproduce it: absorbed); <0 = never
    pu_cons_cap=0                   # cg19 (3) CAPACITY CAP: >0 = each domain keeps at most this many verified windows (weakest-first eviction:
                                    #   the most absorbed, lowest remaining KL, go first)
    pu_cons_eval=4                  #   held-out batches per domain for the phase's before/after diagnostics
    trace_lesion=()                 # cg19 (2) TRACE LESION: true domains whose visits are SKIPPED from pass trace_lesion_pass (0-based) on: no traces,
    trace_lesion_pass=2             #   no replay (their old dreams stay) - does the knowledge hold without the hippocampus?
    sleep_nrem=0.5                  #   share of them NREM (hippocampal: re-replay the long-term store's tagged windows, highest signal first; retire)
                                    #   the rest REM (cortical: dreams only, every step); needs cd_store_cap > 0 for NREM
    sleep_ctrl=False                #   control: the same extra steps, but awake (the visit simply continues)
    lm_rank=-1                      # >=0: LOW-RANK DREAM MERGE (REM-like weight-space consolidation) after every no-real-text visit: for each old domain
                                    #   fit the shared-trunk update that restores its dreams' stored targets (lm_steps Adam steps), truncate it to rank lm_rank
                                    #   (0 = full rank), merge the domains' updates (lm_merge), and apply the largest scale that passes the NO-HARM CHECK
    lm_steps=20
    lm_lr=1e-3
    lm_rows=16                      #   dream rows per fitting step
    lm_val=32                       #   held-out bank rows per domain for the check (never fitted)
    lm_merge='ties'                 #   'ties' (trim 80% smallest, elect sign, mean of agreeing) | 'mean' | 'sum'
    lm_scales=(1.0,0.5,0.25)
    lm_eps=0.0                      #   no old domain's held-out dream KL may rise above (1 + lm_eps) x its value before
    lm_cur_eps=0.01                 #   and the visited domain's last verified replays may not move by more than this KL (nats/byte)
    sem_share=0.0                   # >0: SEMANTIC ROWS (shared memory): every episode admitted to the long-term store also leaves a TRACE-FREE copy in its
                                    #   domain's semantic bank (real verified bytes + the trace-reading teacher's evidence-blended targets, top-k); in dream
                                    #   batches each old-domain row is a semantic row with this probability (real-text protection, ~1000x smaller than a trace)
    nrem_res=0                      # >0: NREM v1 - a RESERVOIR of the visit's verified windows (bytes + the frozen teacher's evidence-blended targets, top-k,
                                    #   + log q(y)); in the sleep phase (sleep_phase, sleep_nrem) they are re-taught offline, no traces needed (frozen teacher)
    nrem_tgt='teacher'              #   'teacher': KL to the stored teacher targets | 'bytes': cross-entropy on the stored verified bytes only (no teacher information in sleep)
    nrem_mix=0.0                    #   CROSS-DOMAIN NREM: this share of every NREM batch is drawn from OTHER domains' kept samples (each domain keeps the sample of
                                    #   its latest visit; replaced when the domain is visited again); each window is taught under its own domain
    nrem_mix_sel='signal'           #   'signal': other-domain windows with the highest remaining signal | 'rand': uniform
    nrem_own_sel='signal'           #   current-visit windows: 'signal' (highest remaining) | 'rand' (uniform; use with nrem_retire<0)
                                    #   visit's teaching weight is unchanged (normalised by its own windows)
                                    #   teaching weights) instead of recalled ones - plain replay vs recall
    sleep_ctrl_bytes=False          #   with sleep_ctrl: the extra AWAKE steps teach the fresh checked replays by next-byte cross-entropy only (no teacher
                                    #   targets, no upkeep loss) - 'sleep rebuilt from traces'
    cd_bytes_all=False              # pass-2 replay steps teach the checked replays by next-byte cross-entropy on the verified bytes INSTEAD of the KL to
                                    #   the frozen teacher's (evidence-blended) targets; the teacher only regenerates and checks (the upkeep loss is kept)
    cd_bytes_w=1.0                  #   with cd_bytes_all: the share of the byte CE; the rest stays the KL to the teacher's targets (0.9 = mostly bytes)
    nrem_k=8                        #   windows per NREM step, highest remaining reducible signal first
    nrem_retire=0.25                #   retire a window when its remaining signal falls to this share of its value at storage
    cd_gate_keep=0.0                # >0: SURPRISE-GATED REPLAY (test): only the most surprising share of each call's replayed pieces teaches (surprise = the plain
                                    #   model's loss on the piece); the rest get weight 0. Diagnostic: surprise predicts the replay signal (r 0.80-0.99 locally)
                                    #   x the share of disagreeing positions in its piece (novel pieces trust the evidence more)
    prot_decay=1.0                  # <1: PROTECTION DECAYS WITH DISUSE: an old domain's dream rows are weighted prot_decay ** (visits since its last visit)
    cd_sig_every=0                  # >0: REPLAY-SIGNAL DIAGNOSTIC every this many conduit calls (no training effect): distribution of the learning signal per
                                    #   replayed piece, how concentrated it is, and whether the surprise at experience predicts it (gating before replaying)
    cd_evid_w=0.0                   # EVIDENCE TARGETS (pass-2 closed loop): at positions where the teacher's top byte differs from the VERIFIED replayed byte,
                                    #   the target becomes (1 - w) x teacher + w x that byte (the model's own verified reconstruction, no real text). Fact test:
                                    #   with teacher-only targets a corrected fact never overwrote an entrenched one (self-distillation confirmation bias)
    dream_prio=0.0                  # cg16: PRIORITISED DREAM ROWS within each old domain's bank: this share of rows is drawn in proportion to the row's KL
                                    #   the last time it was used (rows never used: the domain's mean; no extra forward), the rest uniformly. Local dream_test:
                                    #   forgetting -8% (4 rows/step), -2% (every 2nd step), -3% (16 rows), no cost to learning
    dream_prio_sync=8               #   priorities copied to the host every this many dream steps (one sync)
                                    #   bank write only the rest is re-sampled, and ALL rows get fresh targets from the current weights (the GPU writes a
                                    #   domain's bank right after its own visit, so stale pass-1 targets would pull towards the weaker pass-1 model). Local
                                    #   prot2 test (anchored inputs AND targets): drift +0.031 vs +0.119 regenerated, +0.010 fully fixed
                                    #   update because every dream step is clipped to norm 1 (only the real/dream mix changed), so raise the clip instead
                                    #   behaviour there (it acted only once old domains existed and settled at 0.25-0.28 from the second visit)
    trunk_lr_mult=1.0               # Adam CONTROL for muon: the Adam update of the same 2-D block weights scaled by trunk_lr_mult (everything else unchanged)
    sim_diag=False                  # CROSS-DOMAIN SIMILARITY DIAGNOSTIC: every seen domain is evaluated after EVERY visit ('[allbpc]' lines: the measured
    sim_rows=64
    borrow_aff=0.0                  # >0: AFFINITY-WEIGHTED BORROWING - at each visit start the old heads score the first real batch; old domain d's borrowing
    inf_hjepa=0                     # 18 Dec kra149 HIERARCHICAL JEPA KEY (needs film_k > 0): 1 = the FiLM code of every block comes from the closed-form slow code
                                    #   of that block's own states (causal, label-free) instead of the domain label; 2 = key + label code; 3 = key fitted and observed only (FiLM keeps the label); 0 = label (off)
    hj_warm=100                     #   first fit after this many steps of the first visit; refit at every visit end
    hj_fast=1                       # 21 Dec kra163f SPEED: the key's two-stage average by an exact chunked scan (O(T x 64) per position) instead of
                                    #   the (T x T) kernel; same key to float rounding
    hj_graphs=0                     # 21 Dec kra163f SPEED: keep the generation CUDA graphs (cd_graph, samp_graph) on with the key - its parameters and
                                    #   the sampler's carried state are updated IN PLACE; the graphs' self-checks fall back to eager on any mismatch
    hj_res=256                      #   reservoir of raw training windows the key is refitted on (recomputed with the current weights)
    hj_alpha=0.0625                 #   rate of the causal two-stage exponential average that turns the slow features into the key
    hj_past=16                      #   CCA views: mean of the last hj_past states ...
    hj_fut=32                       #   ... vs mean of the next hj_fut states (at most a quarter of the window)
    hj_ridge=0.001                  #   ridge on the CCA covariances (x their mean diagonal)
    hj_remap=1                      #   map every refitted key onto the previous key coordinates (least squares on the reservoir)
    hj_detect=0                     # 18 Dec kra150 BOUNDARY-FREE stage A (needs inf_hjepa): 1 = KEY SWITCH DETECTOR readout - each step's key (deepest
                                    #   block, real rows) against the running mean / spread since the last change; flagged above hj_det_thr for
                                    #   hj_det_run steps in a row, after hj_det_min steps of reference (the model is unchanged)
    hj_det_thr=6.0
    hj_det_run=3
    hj_det_min=30
    hj_switch_frac=0.0              #   >0: UNANNOUNCED SWITCHES (test environment): every visit after the first starts by continuing the PREVIOUS
                                    #   visit's domain for this share of its steps (routing sees that text), then switches without notice
    film_k=0                        # >0: SIMILARITY-SHAPED FiLM CONTROLLER (needs pu_k > 0 for the row tags): each domain has a code e_d (film_k numbers);
    film_aff=True                   #   a NEW domain's code starts as the affinity-weighted mix of the old codes (softmax(-bits / film_tau) of the old heads on
    film_tau=0.25                   #   its first batch) - related domains start with shared modulation; False: random code (control)
    dp_steps=1                      # 2: DELTAPRODUCT (Siems et al. 2025) - two delta-rule writes per token (keys/values/strengths from extra projections
    pu_dream_grad=False             # True = the old behaviour (dream rows train their domain's private trunk units through every dream-row loss, BORROWING
    pu_k=0                          # >0: PRIVATE TRUNK UNITS - every block gets pu_k extra MLP units per domain, used only by that domain's rows (dreams by
    inh_rank=0                      # >0: LEARNED INHIBITORY GATES on every block's MLP hidden units: inhibition i = sigmoid(c + (LN x) A B) (rank inh_rank,
    cgate=0.0                       # >0: CONFLICT-DRIVEN, CONTEXT-KEYED GATES on every block's MLP hidden units. Each domain owns a gate vector (keyed by the
    ngpi=()                         # PRIVATE INPUT ROWS: per-domain hashed n-gram tables (these orders) added to the trunk's INPUT (next to the shared
    fz_diag=False                   # WHERE IS THE FORGETTING (diagnostic, no effect on training): (1) every old domain's BPC after every later visit
    xdg=0.0                         # >0: CONTEXT-DEPENDENT GATING (Masse et al. 2018) - each domain uses a fixed random subset (keep share xdg) of every
    side_w=0                        # >0: LADDER SIDE NETWORK of width side_w, switched on when the trunk freezes (freeze_bottom/freeze_after): it reads
    side_dream=True                 #   False: dream rows' side contribution is detached (no dream protection of the side network)
    fcp_tables=0                    # >0: FEATURE-CODED PRIVATE TABLES - fcp_tables per-domain tables of 2^fcp_bits rows, indexed by the signs of fixed random
    adam_fused=False                # SPEED: fused CUDA Adam (one kernel for all parameters; GPU only)
    bank_targets=0                  # >0: STORED TARGETS - at the bank write, the visit-end weights' top-k log-probabilities per byte are stored
    bank_tgt_cpu=False              #   keep the stored targets in CPU memory (rows moved to the device per step)
    bank_tgt_chunk_big=0            # >0: rows per target forward when the CHUNKED delta solve is active (no T x T matrices held), e.g. 128 - fewer, larger passes
    bank_tgt_chunk=32               #   rows per forward when the targets are computed (the torch solve holds B x heads x T^2 matrices)
    bank_tgt_tail='bin'             #   'bin': KL over the top-k bytes + ONE bin for the rest (the student's tail shape is free); 'uniform'
    dream_bank=0                    # >0: REPLAYED DREAM BANK instead of the sequential streams: at the end of each domain's visit, this many dream
    dream_parallel=0                # >0: PARALLEL (JACOBI) DREAMS instead of the sequential streams: each step, dream_batch rows of the CURRENT
    dream_early_mult=1.0            # EARLY-VISIT DREAM BOOST: dream weight x this at the visit start, falling linearly to x1 at dream_early_steps
    dream_early_steps=200           #   (drift peaks early in each visit: the newest old domain's dream KL 0.061 at step 200 -> 0.009 at step 800)
    kl_pos_diag=False               # DIAGNOSTIC (evaluation only): teacher -> live KL by position on REAL held-out old-domain text vs on dreams
    dream_content=0                 # >0: CONTENT-ONLY DREAMS in the top dream_content blocks: dream rows' inputs to the output ("content") projections
    dream_route=None                # PER-LAYER DREAMS (streams): multipliers on the dream-KL gradient reaching each part, (emb, b0, b1, ...), e.g.
    strand_kind=None                # CROSS-DOMAIN STRANDS (streams): 'switch' = teacher A writes, teacher B continues from a random point;
    strand_share=0.25               #   share of each dream batch (the single-domain streams supply the rest)
    strand_route=None               #   gradient multipliers for strand rows (default: dream_route), e.g. (0,0,0,1,1) = blocks 2-3 only
    strand_gap=32                   #   switch strands: no KL for this many positions after the switch (teacher B settling on A's context)
    strand_floor=0.1                #   pairs drawn by data-free HEAD CONFUSION (pairs the old heads confuse = where domains share the network),
    strand_pair_mode='confusion'    #   'confusion' (pairs the heads confuse), 'anti' (pairs they separate best) or 'uniform'
    strand_blend_w=0.5              #   blend strands: mixture weight of teacher A
    strand_anchor=0.0               #   weight per block of OLD-SUBSPACE feature anchoring on strand rows: relative error of the block output's
    strand_anchor_blocks=(2,3)      #   component inside the top directions (strand_anchor_energy of the energy) of the visit-start network's
    share_blocks=None               # DREAM ONLY THE SIMILARITIES in these blocks, e.g. (2,3): the dream gradient reaching each block's own
    share_spec=0.0                  #   multiplier for the remaining (domain-specific) component (0 = similarities only)
    share_keep=1.0                  #   multiplier for the shared component (0 with share_spec=1 = 'differences only')
    share_thr=0.6                   #   shared = eigenvalue of the mean of the domains' projectors >= this (~ used by more than half the domains)
    dream_steer=0.0                 # DRIFT-STEERED DREAMS (streams): per-domain weight on the dream KL = (EMA of that domain's KL on its FRESH
    mix_window=0                    # SPEED A1 - WINDOWED WY SOLVE: >0 = each output reads only the previous >= mix_window positions (overlapping
    samp_lowp_mm=False              # SPEED (bank write): windowed sampler's window products in bf16 straight from the bf16 window (was: the whole
    samp_window=0                   # SPEED A2 - WINDOWED SAMPLER: >0 = the recurrent sampler keeps the last samp_window rank-1 writes per head
    samp_bf16=False                 #   (u_j, k_j and the decay up to now) instead of the full state matrix; bf16 storage of u, k
    samp_rescore=True               #   with the windowed sampler, the dreams' KL TARGETS are recomputed by the EXACT teacher in one parallel pass
    gate_every=1                    # SPEED A4 - write gates recomputed every gate_every steps (cached in between; they barely move in a visit)
    shunt_lazy=False                # SPEED A5 - shunt = live weights - visit-start copy, formed only when it is needed (merges), instead of
    merge_dream_fwd=False           # SPEED A6 - real batch and dream batch in ONE forward pass (statistics from the real rows only; identical)
    cov_skip=False                  # SPEED - no running input covariances when nothing uses them (orthogonal gate off)
    lwf_metric=False                # B1 - FISHER-METRIC current-batch KL: sum over old heads of KL(teacher||live) ~ 0.5 df^T G df with G = sum_d
    lwf_every=1                     # B2 - current-batch KL (and its teacher pass) only every lwf_every steps, weight x lwf_every
    ngram_emb=()                    # C1 - HASHED BYTE N-GRAM EMBEDDINGS, e.g. (2,3,4): one table per n (ngram_size rows, zero-initialised, sparse
    ngram_size=8192                 #   updates); teachers hold a frozen copy per visit (drift is protected by the KL / dreams); an int or one per order
    ngram_hashes=1                  #   hashes per order (rows summed, as a Bloom / count-min embedding): fewer harmful collisions
    ngram_sparse=False              #   LAZY (sparse) Adam for the n-gram tables: only rows used in the step move (no momentum drift of unused rows,
    ngram_protect=0.0               #   FREQUENCY-BASED ROW PROTECTION: a row's step x 1/(1 + ngram_protect x u/mean u), u = its accumulated usage
    ngram_opt='adam'                #   table optimiser with ngram_sparse: 'adam' (lazy Adam) or 'count' (OPTIMISER-FREE COUNTING RULE: each used
    ngram_count_n0=50.0             #   uses before the counting rule's rate starts to fall
    ngram_count_p=0.5               #   decay exponent (1 = running mean, 0.5 = AdaGrad-like)
    ngram_count=()                  # NON-BACKPROP COUNT PREDICTOR, e.g. (1,2,3,4): next-byte counts after the last L bytes (count-min sketches,
    ngram_count_rows=65536          #   rows per sketch for L >= 2
    ngram_count_hashes=2            #   sketches per order for L >= 3 (count-min: the minimum over them)
    ngram_count_D=0.75              #   absolute discount
    ngram_lr_mult=1.0               #   learning-rate multiplier for the LAZY optimiser (lazy Adam's per-row bias correction gives a rarely used row
    pos_emb=True                    # False: no learned position embedding (zeroed and frozen; the n-gram tables and the recurrence carry position)
    lattn_blocks=()                 # C2 - SLIDING-WINDOW ATTENTION mixer in these blocks: softmax over the previous lattn_window positions of
    lattn_window=32                 #   scale x cos(k_t, k_j) + a learned relative-position bias per head, plus a null slot (can read nothing)
    lattn_query=0                   #   3 Dec kra70 HYBRID TRUNK: 1 = a SEPARATE query projection in the attention blocks (starts as a copy of
                                    #   the key projection); with the key reading (0, C2) attention cannot easily form a copying circuit
    mix_sharp_blocks=()             # 2 Jan kra209 SHARP READ beside the delta-rule read in these blocks (0-based): a softmax over the block's OWN
    mix_sharp_window=256            #   keys of the previous mix_sharp_window positions (learned sharpness per head, start 8 x cosine; learned
                                    #   relative bias; a null slot), read with the block's query, added to the delta read through a per-head gain
                                    #   that starts at ZERO (the block starts out computing exactly the plain mixer). The delta read is a
                                    #   weighted BLEND of every write, so repeated names dominate (GPU kra208: read flatness 0.86-0.91 in every
                                    #   block, name routing in blocks 2-3 below chance); a softmax keeps the candidates apart and commits at the
                                    #   query. Local toy (sharp2, 3 seeds): copy rate -0.05 / -0.05 / -0.07, held-out bits better on all three,
                                    #   pronoun use -0.16. The window keeps the memory bounded (lifelong streams)
    mix_sharp_dim=256               # 2 Jan kra209b: the sharp read has its OWN small query / key / value projections of this width (split into
    mix_sharp_heads=4               #   mix_sharp_heads heads) and a zero-initialised output projection into the state (kra209 read at the full
                                    #   state width: a 256-position ring of 1088-wide keys per dream row ran the GPU out of memory)
    mix_sharp_adam_out=False        # 2 Jan kra209c: the sharp read's zero-start output projection is stepped by Adam, not Muon (Muon's step size
                                    #   does not depend on the gradient; kra209b block 2's sharp read outgrew the delta read in one visit)
    mix_sharp_nocopy=False          # 2 Jan kra209c: the sharp read is bypassed (and its parameters left out) in the copy warm-up and copy-keep
                                    #   batches (kra209b visit 1: name copying 0.20 against 0.42, copy-keep loss 3.19 against 3.91 bits)
    mix_sharp_diff=0                # 2 Jan kra210 DIFFERENTIAL SHARP READ (Ye et al. 2024): the sharp read minus lam_t x a second sharp read (own
                                    #   query / key, same values), lam_t = sigmoid(W h) per head >= 0 (starts 0.2): weights can be negative. Toy
                                    #   (seed 4): copy rate 0.48 / 0.53 / 0.55 against the sharp read's 0.47 / 0.62 / 0.56, bits 0.306
    muon_skip_bias=0                # 2 Jan kra210: the 2-D bias-like block parameters (private-unit biases pu_b, FiLM film_g / film_b) stepped by
                                    #   Adam, not Muon (Muon gives them fixed-size orthogonalised steps)
    inf_trunk_ref_pad=0             # 2 Jan kra210 READOUT: the who-is-who minimal pairs again behind a neutral prefix of over 64 bytes, so the pair sits
                                    #   past the key-weighting block at byte 64 (the pairs are 63-69 bytes: otherwise read under neutral key weights)
    samp_query=False                # 2 Jan kra209c DREAM SAMPLER FIX: with a separate query (mix_query) the recurrent sampler reads the memory
                                    #   after the write with the query, as training does (it read before the write with the key: dreams came
                                    #   from a slightly different model); off = the old sampler (control)
    inf_surp_bound_readout=0        # 2 Jan kra209c READOUT: delta-rule write size beta x |v - S k| per byte against the byte reader's name spans
    inf_radial_readout=0            # 2 Jan kra209c READOUT: raw state norm of stored spans against look-alikes and never-read spans (no extra pass)
    parallel_block=False           # C3 - PARALLEL BLOCKS: the MLP reads the block input (its own LayerNorm) instead of the mixer's output
    state_spec_diag=()              # DIAGNOSTIC (evaluation only), at the end of these visits (dom ids): spectrum of each block's recurrent
    state_spec_ranks=(2,4,8,16,32)
    state_spec_rows=16
    write_gate_open=False           # ABLATION: every write gate (unit, channel, embedding thresholds) forced open - updates pass in full, but the
    cov_diag=False                  # DIAGNOSTIC: real-text drift (teacher -> live KL) by byte type vs how often each type appears in real text
    feat_drift_diag=False           # DIAGNOSTIC (evaluation only): per-block feature drift on real old-domain text (each visit; and since each
    mix_local_blocks=()             # 6. LOCAL FILTER BLOCKS: in these blocks the delta-rule memory (whose beta collapses to ~0.01 in block 0) is replaced
    mix_local_width=8               #    by a causal depthwise filter over the previous mix_local_width values (no key projection, no solve)
    block_extra=None                # CAPACITY: per-block extra width as a fraction of the base state/MLP units, e.g. (0,0,0,0.5)
    block_extra_mode='start'        # 'start' = active from initialisation (a wider block); 'fresh' = held in reserve and an equal
    uniq_rate=0.002                 # adaptation rate of each block's 'seen so far' input statistics (~350-step half-life)
    uniq_base_rate=0.005            # adaptation rate of the block's typical novelty level
    uniq_thr=1.25                   # activate when novelty / typical novelty exceeds this
    uniq_shrink=0.1                 # covariance shrinkage for the whitened distance
    uniq_min_stats=50               # steps of statistics before the detector starts
    uniq_warmup=200                 # no activation before this many steps of detector history
    recruit_every=25                # steps between activation decisions
    recruit_rate=0.5                # units per event = recruit_rate * base count * min(ratio - 1, 2)
    orth_energies=(0.5,0.8,0.9,0.99)  # old-subspace energy thresholds (trade-off curve) for the layer-level counterfactual
    orth_unit_energy=0.9            # per-unit subspace energy (protected MLP units)
    use_write_threshold=True
    theta_low=0.5; theta_high=1.5   # random base threshold range (drive is normalized to mean 1)
    theta_temp=0.2                  # softness of the threshold gate
    imp_alpha=1.0                   # threshold rise per unit of accumulated importance
    theta_floor=0.05                # min write so sub-threshold units can still wake up
    min_eligible=0.15               # grow if fraction of eligible units falls below this
    min_fresh=128           # every domain gets this many fresh units (later domains don't overwrite earlier)
    seq_len=256; batch_size=16
    lr=2e-3; steps_per_task=800
    meta_lambda=0.5      # weight on plasticity vs forgetting in the FD meta-objective
    meta_every=10        # measure the gate's forgetting effect every N steps
    meta_lr=1e-3         # MAML meta-controller optimizer LR
    buffer_batches=4                 # prior-task examples kept for the forgetting signal
_CONFIG_DEFAULTS={k:v for k,v in vars(Config).items() if not k.startswith('__')}   # driver resets class attrs per run
PILE_DOMAINS=["Gutenberg (PG-19)","Wikipedia (en)","ArXiv","PubMed Abstracts","FreeLaw"]
BASE_DOMAINS=list(PILE_DOMAINS)
# Measured intrinsic difficulty (converged-alone BPC, from measure_difficulty.py diagnostic).
# Used to PROACTIVELY widen the shared manifold for hard domains (ArXiv hardest) before
# training them - giving hard content room from the start, rather than a reactive trigger.
DOMAIN_DIFFICULTY={"Gutenberg (PG-19)":2.398,"Wikipedia (en)":2.629,"ArXiv":2.661,
                   "PubMed Abstracts":2.137,"FreeLaw":2.149}

def sample_theta(n, device=None):
    """Random base impedance per neuron. Every distribution uses the SAME n uniform draws, so the
    global RNG stream (and hence data order) is identical across distributions."""
    lo,hi,dist=Config.theta_low,Config.theta_high,Config.theta_dist
    u=torch.rand(n,device=device)
    if dist=='uniform': return u*(hi-lo)+lo
    if dist=='constant': return torch.full_like(u,(lo+hi)/2)
    if dist=='lognormal':            # median (lo+hi)/2, heavy right tail: a few very hard-to-write units
        z=torch.erfinv(2*u.clamp(1e-6,1-1e-6)-1)*math.sqrt(2)
        return (lo+hi)/2*torch.exp(Config.theta_sigma*z)
    if dist=='bimodal':              # most units easy (lo..mid); a reserve fraction hard (hi..hi+1)
        f=Config.theta_reserve
        return torch.where(u<1-f, lo+(u/(1-f))*((lo+hi)/2-lo), hi+(u-(1-f))/f)
    raise ValueError(dist)

# names this module uses at run time from modules that load after it; platypus/__init__.py links them once every module is loaded
_LATE = {
    'bank_roll': 'platypus.dream_bank',
    'dream_cap': 'platypus.dream_bank',
    'dream_refresh': 'platypus.dream_bank',
    'forget_diag': 'platypus.diagnostics',
    'inf_probes': 'platypus.inference.probes',
    'noise_diag': 'platypus.protection',
    'recon_sleep': 'platypus.diagnostics',
    'sim_diag': 'platypus.protection',
    'stale_diag': 'platypus.diagnostics',
}
