"""27 Dec kra187 READOUT - WHAT THE TRUNK'S STATES CARRY (inf_tp_readout; readout only, nothing is trained into the model).
Local test (rule world, 27 Dec): learned attention over entity slots reached 0.87-0.89 against 0.96 for hand-made features, because label-free word
vectors did not separate pronoun classes (she~her 0.27-0.33, she~his 0.27-0.32) or gender. Attention at the entity and pair levels can only use what the
trunk's states carry, so this measures it directly, with linear probes on the trunk's passage codes (_jepa_emb: hidden states averaged over the passage):
  PRONOUN CLASS  a probe trained on SUBJECT pronouns (She / He / It / They in 8 frames) tested on POSSESSIVES (Her / His / Its / Their): does the trunk
                 put she and her together? (chance 0.25)
  NAME GENDER    first names in frames, probe trained on half the names and tested on the other half (chance 0.5); and the She-vs-He direction from the
                 pronoun frames applied to the name frames (does the pronoun direction carry over to names?)
  ENTITY TYPE    benchmark entity names alone, gold types (PER, ORG, LOC, TIME, NUM, MISC), probe trained on half the entities: trunk codes against a
                 byte-trigram bag of the same names and the majority class
The labels are used only to score the probes."""
import time
import zlib
import numpy as np
import torch
from platypus.common import _fail

_FEM = ('Mary', 'Anna', 'Sarah', 'Emma', 'Laura', 'Julia', 'Sophie', 'Clara', 'Helen', 'Alice', 'Grace', 'Emily', 'Lucy', 'Rose', 'Kate', 'Jane',
        'Maria', 'Elena', 'Ingrid', 'Fatima', 'Olivia', 'Charlotte', 'Margaret', 'Elizabeth')
_MAL = ('John', 'Peter', 'David', 'James', 'Thomas', 'Paul', 'Mark', 'George', 'Henry', 'Robert', 'William', 'Edward', 'Frank', 'Simon', 'Hugo', 'Karl',
        'Pedro', 'Ivan', 'Omar', 'Lars', 'Oliver', 'Charles', 'Richard', 'Michael')
_SUBJ_FRAMES = ('{} went home.', '{} was born in Lyon.', 'Then {} left the city.', '{} worked for the company.', 'Later {} moved to Rome.',
                '{} studied at the college.', 'In 1990 {} married.', '{} died in Paris.')
_POSS_FRAMES = ('{} house was old.', 'Later {} family moved to Rome.', '{} first book was a success.', 'Then {} career began.',
                '{} name was known.', 'In 1990 {} father died.', '{} work was praised.', 'At last {} home was sold.')
_NAME_FRAMES = ('{} Smith went home.', '{} Brown was born in Lyon.', 'Then {} Weber left the city.', '{} Costa worked for the company.')


def _ridge_fit(X, y, k, lam=1.0):
    mu = X.mean(0); Xc = X - mu; U, S, Vt = np.linalg.svd(Xc, full_matrices=False); r = min(64, Vt.shape[0]); P = Vt[:r].T / (S[:r] / np.sqrt(max(1, len(X) - 1)) + 1e-6)
    Z = Xc @ P; Y = np.eye(k)[y]; W = np.linalg.solve(Z.T @ Z + lam * np.eye(r), Z.T @ (Y - Y.mean(0)))
    return lambda Xn: ((Xn - mu) @ P) @ W


def tp_readout(model, cfg, vis, ents=None):
    """ents: optional list of (name, type) - the benchmark entities; read from the embedded benchmark when None."""
    from platypus.inference.jepa import _jepa_emb
    t0 = time.time(); out = []
    emb = lambda txts: _jepa_emb(model, [t.encode('latin-1', 'replace') for t in txts]).float().cpu().numpy()
    try:
        P = ('She', 'He', 'It', 'They'); Pp = ('Her', 'His', 'Its', 'Their')
        Xs = emb([f.format(p) for p in P for f in _SUBJ_FRAMES]); ys = np.repeat(np.arange(4), len(_SUBJ_FRAMES))
        Xp = emb([f.format(p) for p in Pp for f in _POSS_FRAMES]); yp = np.repeat(np.arange(4), len(_POSS_FRAMES))
        f1 = _ridge_fit(Xs, ys, 4); f2 = _ridge_fit(Xp, yp, 4)
        a12 = float((f1(Xp).argmax(1) == yp).mean()); a21 = float((f2(Xs).argmax(1) == ys).mean())
        sh = (ys == 0) | (ys == 1); fg = _ridge_fit(Xs[sh], ys[sh], 2)
        out.append(f"PRONOUN CLASS (subject -> possessive; chance 0.25): {a12:.2f} | possessive -> subject {a21:.2f}")
        Fn = [f.format(n) for n in _FEM + _MAL for f in _NAME_FRAMES]; Xn = emb(Fn); yn = np.repeat(np.r_[np.zeros(len(_FEM)), np.ones(len(_MAL))].astype(int), len(_NAME_FRAMES))
        nid = np.repeat(np.arange(len(_FEM) + len(_MAL)), len(_NAME_FRAMES)); tr = (nid % 2 == 0)
        fn = _ridge_fit(Xn[tr], yn[tr], 2); ag = float((fn(Xn[~tr]).argmax(1) == yn[~tr]).mean())
        ax = float((fg(Xn).argmax(1) == yn).mean())                              # She(0) vs He(1) direction applied to female(0) / male(1) names
        out.append(f"NAME GENDER (held-out names; chance 0.50): {ag:.2f} | the She-vs-He pronoun direction applied to names {ax:.2f}")
    except Exception as e: _fail('inference.tprobe:pron'); out.append(f"PRONOUN / GENDER unavailable ({type(e).__name__}: {e})"[:200])
    try:
        if ents is None:
            from platypus.inference.probes import _bench
            G = _bench(cfg); tp = G.get('ent_type', {}); ents = [(n, tp.get(str(e))) for e, n in G['ent_name'].items() if tp.get(str(e))]
        T = sorted({t for _, t in ents}); ents = sorted(set((n, t) for n, t in ents if 2 <= len(n) <= 60))[:3000]
        if len(ents) >= 60:
            y = np.array([T.index(t) for _, t in ents]); tr = np.array([zlib.crc32(n.encode('utf-8', 'replace')) % 2 == 0 for n, _ in ents])
            X = emb([n for n, _ in ents]); f = _ridge_fit(X[tr], y[tr], len(T)); at = float((f(X[~tr]).argmax(1) == y[~tr]).mean())
            B = np.zeros((len(ents), 4096))
            for i, (n, _) in enumerate(ents):
                s_ = f" {n.lower()} "
                for j in range(len(s_) - 2): B[i, zlib.crc32(s_[j:j + 3].encode('utf-8', 'replace')) % 4096] += 1
            fb = _ridge_fit(B[tr], y[tr], len(T)); ab = float((fb(B[~tr]).argmax(1) == y[~tr]).mean())
            maj = float(np.mean(y[~tr] == np.bincount(y[tr]).argmax()))
            out.append(f"ENTITY TYPE ({len(ents)} benchmark names, {len(T)} types, held-out half): trunk {at:.2f} | byte trigrams {ab:.2f} | majority {maj:.2f}")
    except Exception as e: _fail('inference.tprobe:type'); out.append(f"ENTITY TYPE unavailable ({type(e).__name__}: {e})"[:200])
    print(f"  [WHAT THE TRUNK CARRIES | visit {vis + 1}] (kra187 readout; linear probes on passage codes, labels only to score; local rule-world word vectors: "
          f"she~her 0.27-0.33, no gender split) || " + " || ".join(out) + f"  ({time.time() - t0:.0f} s)", flush=True)
