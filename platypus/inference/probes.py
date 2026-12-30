"""Planted probe chains, prose variants and the real-text benchmark."""
import numpy as np
import re as _re_inf
from platypus.common import (
    _set_global,
)
from platypus.config import (
    PILE_DOMAINS,
)
from platypus.inference.units import (
    _INF_REL, _INF_SYL, _UNITS, _UnitName, _UnitTrip, _units_on,
)

_INF={'probes':None}
def _inf_phrase(t): return t.split('{a} ')[1].split(' {b}')[0]
def inf_probes(cfg):
    """the probe chains (cached): list of dicts {names:[A,B,C(,D)], rels:[phrase...], doms:[dX,dY(,dZ)], facts:[(dom, sentence)]}"""
    if _INF['probes'] is not None: return _INF['probes']
    if _units_on(cfg) and str(getattr(cfg,'inf_units_mode','rank'))=='bytes':   # 1 Dec kra66-B: byte names (inference.bytenames)
        from platypus.inference.bytenames import by_install; by_install(); _UNITS['on']=True
    elif _units_on(cfg):                                                        # cg20s: RULE-FREE: names and facts come from the learned lexicon
        _set_global('_INF_NAME',_UnitName()); _set_global('_INF_TRIP',_UnitTrip()); _UNITS['on']=True
    elif int(getattr(cfg,'inf_name_strict',0)):                                 # cg20i: a name never touches a letter or a non-ASCII byte (no 'Katar' out of 'Katariny')
        _set_global('_INF_NAME',_re_inf.compile(rb'(?<![A-Za-z\x80-\xff])[A-Z][a-z]{3,11}(?![A-Za-z\x80-\xff])'))
    nd_=len(PILE_DOMAINS); rs_=np.random.RandomState(int(cfg.seed)+2020); used=set(); ch=[]
    def nm():
        while True:
            n_=''.join(rs_.choice(_INF_SYL,rs_.randint(2,4))); n_=n_[0].upper()+n_[1:]
            if int(getattr(cfg,'inf_probe_rare',0)) and not any(ch_ in n_.lower() for ch_ in 'qxz'): continue   # cg20j: invented names carry q, x or z (no collision with real words)
            if 5<=len(n_)<=10 and n_ not in used: used.add(n_); return n_
    for k_ in range(int(cfg.inf_probes)):
        h_=3 if rs_.rand()<float(cfg.inf_hops3) else 2; n_=[nm() for _ in range(h_+1)]; tp_=[_INF_REL[rs_.randint(len(_INF_REL))] for _ in range(h_)]
        ds_=[int(rs_.randint(nd_))]
        for _ in range(h_-1): ds_.append(int((ds_[-1]+1+rs_.randint(nd_-1))%nd_))   # consecutive facts in DIFFERENT domains
        ch.append({'names':n_,'rels':[_inf_phrase(t_) for t_ in tp_],'doms':ds_,'facts':[(ds_[i_],tp_[i_].format(a=n_[i_],b=n_[i_+1])) for i_ in range(h_)],'api':False,'tp':tp_})
    uf_=float(getattr(cfg,'inf_upd_frac',0.0))
    rsu_=np.random.RandomState(int(cfg.seed)+3030)
    for c_ in ch:                                                           # BELIEF REVISION probes (two-hop chains): from pass 2 the first fact changes
        if uf_<=0 or len(c_['names'])!=3 or rsu_.rand()>=uf_: continue
        A_=c_['names'][0]; t0_,t1_=c_['tp'][0],c_['tp'][1]
        if rsu_.rand()<2/3:                                                 #   TRUE UPDATE: 'A r0 B' becomes 'A r0 B2' (planted as often as any fact), plus 'B2 r1 C2'
            B2_,C2_=nm(),nm(); c_['upd']={'type':'true','B2':B2_,'C2':C2_,'new':[(c_['doms'][0],t0_.format(a=A_,b=B2_)),(c_['doms'][1],t1_.format(a=B2_,b=C2_))]}
        else:                                                               #   NOISE: one single contradicting sentence 'A r0 B3'; the old fact stays
            B3_=nm(); c_['upd']={'type':'noise','B3':B3_,'new':[(c_['doms'][0],t0_.format(a=A_,b=B3_))]}
    kf_=float(getattr(cfg,'inf_probe_known',0.0))
    if kf_>0 and not cfg.inf_probe_file:                                        # KNOWN-WORD PROBES: the chain ends in a real place name the trunk already knows
        KP_=['Lisbon','Porto','Seville','Valencia','Bilbao','Lyon','Toulouse','Marseille','Bordeaux','Nantes','Geneva','Zurich','Basel','Vienna','Salzburg',
             'Prague','Krakow','Warsaw','Gdansk','Munich','Hamburg','Dresden','Leipzig','Cologne','Bremen','Antwerp','Ghent','Bruges','Utrecht','Leiden',
             'Bergen','Oslo','Uppsala','Malmo','Aarhus','Turku','Tallinn','Riga','Vilnius','Dublin','Cork','Galway','Glasgow','Leeds','York','Bristol',
             'Oxford','Cambridge','Florence','Venice','Verona','Naples','Turin','Genoa','Bologna','Athens','Sofia','Zagreb','Ljubljana','Budapest']
        rsk_=np.random.RandomState(int(cfg.seed)+8080); rsk_.shuffle(KP_); kk_=0; kn0_=[]
        for c_ in ch:
            if len(c_['names'])!=3 or c_.get('upd') or c_.get('var') or rsk_.rand()>=kf_ or kk_>=len(KP_): continue
            C0_,C1_=c_['names'][2],KP_[kk_]; kk_+=1; c_['names'][2]=C1_; c_['known']=True; kn0_.append(C1_)
            c_['facts']=[(d_,t_.replace(C0_,C1_)) for d_,t_ in c_['facts']]
        _INF['known_c']=kn0_
    vf_=float(getattr(cfg,'inf_probe_variant',0.0))
    if vf_>0 and not cfg.inf_probe_file:                                        # VARIANT BRIDGES: 'Galbriqui ... ' in one fact, 'Galbriqu ...' in the other -
        rsv_=np.random.RandomState(int(cfg.seed)+7070)                          #   an exact-name linker cannot chain them; a fuzzy one can
        for c_ in ch:
            if len(c_['names'])!=3 or c_.get('upd') or rsv_.rand()>=vf_: continue
            B_=c_['names'][1]; V_=B_[:-1] if len(B_)>=6 else B_+'a'
            if V_ in used: continue
            used.add(V_); c_['var']=V_; d1_,s1_=c_['facts'][1]; d0_,s0_=c_['facts'][0]
            kt_=int(getattr(cfg,'inf_probe_variant_k',0)); kc_=int(getattr(cfg,'inf_probe_variant_ctx',0))
            if kt_>0: c_['vtypo']=[(d1_,s1_.replace(B_,V_))]*kt_                 #   RARE TYPO: the fact keeps its spelling; the typo appears k times
            else:
                c_['facts'][1]=(d1_,s1_.replace(B_,V_))
                if kc_>0: c_['vtypo']=[(d0_,s0_.replace(B_,V_))]*kc_             #   SHARED CONTEXT: the variant is also linked to A (k times)
    pf_=float(getattr(cfg,'inf_para_frac',0.0))
    if pf_>0:                                                                   # PARAPHRASE PROBES: facts stated in the usual wording, the paraphrase, or BOTH
        PP_={_inf_phrase(t_):_INF_PARA[_inf_phrase(t_)] for t_ in _INF_REL}; rsq_=np.random.RandomState(int(cfg.seed)+4040); ck_=int(getattr(cfg,'inf_comp_k',2))
        for c_ in ch:
            if c_.get('upd') or c_.get('api') or rsq_.rand()>=pf_: continue
            c_['wd']=[]
            for j_,(dd_,s_) in enumerate(list(c_['facts'])):
                r0_=c_['rels'][j_]; ps_=s_.replace(f" {r0_} ",f" {PP_[r0_]} ",1); u0_=rsq_.rand()
                w0_='both' if u0_<0.4 else ('para' if u0_<0.6 else 'can'); c_['wd'].append(w0_)
                if w0_=='para': c_['facts'][j_]=(dd_,ps_)
                elif w0_=='both': c_.setdefault('extra',[]).append((dd_,ps_))
            oth_=[r_ for r_ in PP_ if r_!=c_['rels'][0]]; rsq_.shuffle(oth_)   # COMPETING RELATIONS: the subject also has facts under other relations
            for r1_ in oth_[:ck_]:
                X_=nm(); u1_=rsq_.rand(); ph_=r1_ if u1_<0.6 else PP_[r1_]
                c_.setdefault('extra',[]).append((c_['doms'][0],f"{c_['names'][0]} {ph_} {X_}."))
                if u1_<0.3: c_['extra'].append((c_['doms'][0],f"{c_['names'][0]} {PP_[r1_]} {X_}."))
    hf_=float(getattr(cfg,'inf_plant_hot',0.0))
    if hf_>0:                                                                   # FREQUENT-ENTITY PROBES: these chains are planted inf_plant_hot_mult times as often,
        rsh_=np.random.RandomState(int(cfg.seed)+6060)                          #   so their names exceed the rarity limit (like 'London' in real text)
        for c_ in ch:
            if not c_.get('upd') and rsh_.rand()<hf_: c_['hot']=True
    if int(getattr(cfg,'inf_prose',0)) and not cfg.inf_probe_file:           # NATURAL-PROSE PROBES: the same facts, written as varied natural sentences
        _inf_prose(ch,cfg)
    _INF['probes']=ch
    print(f"  [inference] {len(ch)} probe chains ({sum(len(c_['rels'])==3 for c_ in ch)} three-hop){(' (templated, invented names)')}"
          f", {sum(len(c_['facts']) for c_ in ch)} fact sentences, each planted x{cfg.inf_plant_k} per pass into its domain's text")
    return ch
_PROSE_STYLES=('template','clause','fronted','cleft','apposition','pronoun','tail','modifier')
def _inf_prose(ch,cfg):
    """rewrite each probe fact (chains without belief-revision updates) in ONE natural-prose style, chosen per fact; the chain keeps its ground truth.
    styles: template (unchanged) | clause ('A, who r B, spent ...') | fronted ('In those years A r B, or so ...') | cleft ('It is B that A r.': object first)
    | apposition ('A r B, a quiet ...') | pronoun ('A arrived early. Later, she r B.': needs a reference) | tail ('A r B and then ...'). With inf_prose_neg > 0
    a NEGATED distractor 'It is not true that A r X.' (X a fresh invented name) is added to that share of chains: it must never be asserted."""
    rs_=np.random.RandomState(int(cfg.seed)+5050); sty_=[s_ for s_ in str(getattr(cfg,'inf_prose_styles',','.join(_PROSE_STYLES))).split(',') if s_]
    tails_=["spent the summer working in the north","was mentioned twice in the annual report","had kept the old notebooks for years","said very little about it at the time"]
    apps_=["a quiet person from the coast","an old friend of the family","the one who kept the records","a familiar name in those circles"]
    fr_=["In those years","According to the letters","For a long time","As far as anyone could tell"]
    neg_=float(getattr(cfg,'inf_prose_neg',0.0)); used_=set(n_ for c_ in ch for n_ in c_['names']); cnt_={}
    def fresh():
        while True:
            n_=''.join(rs_.choice(_INF_SYL,rs_.randint(2,4))); n_=n_[0].upper()+n_[1:]
            if 5<=len(n_)<=10 and any(x_ in n_.lower() for x_ in 'qxz') and n_ not in used_: used_.add(n_); return n_
    for c_ in ch:
        if c_.get('upd') or c_.get('api'): continue
        c_['style']=[]
        for j_,(dd_,s0_) in enumerate(list(c_['facts'])):
            a_,b_,r_=c_['names'][j_],c_['names'][j_+1],c_['rels'][j_]; st_=sty_[rs_.randint(len(sty_))]; c_['style'].append(st_); cnt_[st_]=cnt_.get(st_,0)+1
            if st_=='clause': s1_=f"{a_}, who {r_} {b_}, {tails_[rs_.randint(len(tails_))]}."
            elif st_=='fronted': s1_=f"{fr_[rs_.randint(len(fr_))]}, {a_} {r_} {b_}, or so it seemed."
            elif st_=='cleft': s1_=f"It is {b_} that {a_} {r_.rsplit(' ',1)[0] if r_.split()[-1] in ('with','near','to','of','under') else r_} {r_.split()[-1] if r_.split()[-1] in ('with','near','to','of','under') else ''}.".replace(' .','.')
            elif st_=='apposition': s1_=f"{a_} {r_} {b_}, {apps_[rs_.randint(len(apps_))]}."
            elif st_=='pronoun': s1_=f"{a_} arrived early that day. Later, {'she' if rs_.rand()<0.5 else 'he'} {r_} {b_}."
            elif st_=='tail': s1_=f"{a_} {r_} {b_} and then {tails_[rs_.randint(len(tails_))]}."
            elif st_=='modifier':                                               # prefix / interior adverb / between-suffix (1-2 of them)
                w_=r_.split(' '); u_=rs_.rand(); pre_=["apparently","by all accounts","it seems","still"]; adv_=["closely","directly","mostly","really"]; suf_=["none other than","a certain","the well known"]
                if u_<0.33: w_=[pre_[rs_.randint(4)]]+w_
                elif u_<0.66: w_=w_[:1]+[adv_[rs_.randint(4)]]+w_[1:]
                else: w_=w_+[suf_[rs_.randint(3)]]
                if rs_.rand()<0.4: w_=[pre_[rs_.randint(4)]]+w_ if u_>=0.33 else w_+[suf_[rs_.randint(3)]]
                s1_=f"{a_} {' '.join(w_)} {b_}."
            else: s1_=s0_
            c_['facts'][j_]=(dd_,s1_)
        if neg_>0 and rs_.rand()<neg_:
            X_=fresh(); c_['neg']=X_; c_.setdefault('extra',[]).append((c_['doms'][0],f"It is not true that {c_['names'][0]} {c_['rels'][0]} {X_}."))
    print(f"  [inference NATURAL PROSE] fact styles: "+", ".join(f"{k_} {v_}" for k_,v_ in sorted(cnt_.items()))+f" | negated distractors {sum(1 for c_ in ch if c_.get('neg'))} | e.g. "+" || ".join(repr(s_) for c_ in ch[:4] for _,s_ in c_['facts'][:1]),flush=True)
_BENCH={}
_BENCH_EMB=None   # loaded lazily from platypus/assets/redocred_bench.b85
def _load_bench_emb():
    if globals().get('_BENCH_EMB'): return globals()['_BENCH_EMB']
    import os as _osb
    p_=_osb.path.join(_osb.path.dirname(_osb.path.dirname(_osb.path.abspath(__file__))),'assets','redocred_bench.b85')
    with open(p_,'r',encoding='ascii') as f_: return f_.read().strip()
def _bench(cfg):
    """REAL-TEXT BENCHMARK (Re-DocRED Wikipedia paragraphs, gold relations): documents per domain and the gold answers"""
    p_=str(getattr(cfg,'inf_bench','') or '')
    if _BENCH.get('path')!=p_:
        import json as _js, collections as _co
        G=(_js.loads(__import__('zlib').decompress(__import__('base64').b85decode(_load_bench_emb())).decode('utf-8')) if p_=='embedded' else _js.load(open(p_))); t2e_=_co.defaultdict(set)
        for e_,ts_ in G['ent_tok'].items():
            for t_ in ts_: t2e_[t_].add(int(e_))
        G['_t2e']={t_:es_ for t_,es_ in t2e_.items() if len(es_)<=int(getattr(cfg,'inf_bench_maxamb',1)) and len(t_)>=4 and not t_.islower()}   # distinctive name words only (tightened:
                                                                                        #   a capitalised word of 4+ letters naming ONE entity; 'Arts' / 'American' were matching loosely)
        CH=_co.defaultdict(list)
        for A_,B_,C_,rd_,hb_ in G['chains']: CH[(min(A_,C_),max(A_,C_))].append((B_,rd_,hb_))
        G['_ch']=dict(CH); G['_rel']={(min(a_,b_),max(a_,b_)) for a_,b_,_,_ in G['rel']}; G['_com']={(min(a_,b_),max(a_,b_)) for a_,b_ in G['comention']}
        G['_spec']={k_ for k_,v_ in CH.items() if any(not h_ for _,_,h_ in v_)}; G['_read']={k_ for k_,v_ in CH.items() if any(r_ and not h_ for _,r_,h_ in v_)}
        _BENCH.clear(); _BENCH.update(path=p_,G=G)
    return _BENCH['G']
def inf_plant(raw,cfg,d,p):
    """probe facts, then (inf_bench, first pass) the benchmark documents of domain d, in a shard trimmed so that the visit reads all of it"""
    out=_inf_plant_probes(raw,cfg,d,p)
    if not str(getattr(cfg,'inf_bench','') or '') or int(p)!=0: return out
    dl_=_bench(cfg)['docs'].get(str(int(d)),[])
    if not dl_: return out
    db_=[t_.encode('utf-8') for t_ in dl_]*int(getattr(cfg,'inf_bench_rep',1))
    tgt_=int(cfg.steps_per_task*cfg.batch_size*(cfg.seq_len+1)*float(getattr(cfg,'inf_bench_cover',1.0)))
    b_=bytes(out)[:max(4096,tgt_-sum(len(x_)+1 for x_ in db_))]
    cuts=[m_.end() for m_ in _re_inf.finditer(rb'[.!?] (?=[A-Z])',b_)] or [len(b_)]
    rs_=np.random.RandomState(7100+int(d)); ins=sorted([(int(cuts[rs_.randint(len(cuts))]),x_) for x_ in db_],key=lambda z_: z_[0]); o_=bytearray(); j_=0
    for c_,x_ in ins: o_+=b_[j_:c_]+x_+b' '; j_=c_
    o_+=b_[j_:]
    print(f"  [inference REAL-TEXT BENCHMARK] domain {d}: {len(db_)} documents planted ({sum(len(x_) for x_ in db_)/1e3:.0f} KB) in {len(b_)/1e3:.0f} KB of its own text (the visit reads about {tgt_/1e3:.0f} KB)")
    return bytes(o_)
def _reader_gold_readout(S_,cfg,vis_):
    """READER vs GOLD (11 Nov; inf_reader_gold, with inf_bench): every record of the evidence record (the reader's S_['rel']) and of the fast
    sequence channel's (S_['relc'], inf_reader_chunk) whose two arguments name benchmark entities, scored against the gold relations of the
    embedded Re-DocRED documents: the share that is a gold pair, and how many gold pairs are covered (offline: 36 of 4,726 for the reader,
    325 for the fast channel; ceiling with both entities in one sentence 555)"""
    G=_bench(cfg); t2e_=G['_t2e']; gold_=set()
    for h_,t_,_,_ in G['rel']: gold_.add((min(h_,t_),max(h_,t_)))
    dec_=lambda w_: w_.decode('utf-8','ignore') if isinstance(w_,(bytes,bytearray)) else str(w_)
    def ents_(x_):
        es_=set()
        for w_ in dec_(x_).split(): es_|=t2e_.get(w_,set())
        return es_
    def sc_(R_):
        n_=inb_=hit_=0; cov_=set(); fr_={}
        for (a_,r_),ob_ in R_.items():
            ea_=ents_(a_)
            for b_ in ob_:
                n_+=1
                if not ea_: continue
                eb_=ents_(b_)
                if not eb_: continue
                inb_+=1; ok_=False
                for x_ in ea_:
                    for y_ in eb_:
                        if x_!=y_ and (min(x_,y_),max(x_,y_)) in gold_: cov_.add((min(x_,y_),max(x_,y_))); ok_=True
                hit_+=ok_
                if ok_: fr_[dec_(r_)]=fr_.get(dec_(r_),0)+1
        return n_,inb_,hit_,len(cov_),sorted(fr_.items(),key=lambda kv_: -kv_[1])[:5]
    out_=[]
    for tag_,k_ in (('READER (evidence record)','rel'),('FAST SEQUENCE CHANNEL','relc')):
        if k_ not in S_: continue
        n_,inb_,hit_,cv_,fr_=sc_(S_[k_])
        out_.append(f"{tag_}: {n_} records, {inb_} with both arguments benchmark entities, gold pair {hit_/max(1,inb_):.2f} | GOLD RELATIONS COVERED {cv_} of {len(gold_)} "
                    f"({cv_/max(1,len(gold_)):.3f})"+(f" | commonest gold frames {fr_}" if fr_ else ""))
    print(f"  [READER vs GOLD | visit {vis_+1}] "+" || ".join(out_),flush=True)
def _inf_bench_readout(S_,cfg):
    G=_bench(cfg); t2e_=G['_t2e']; CH=G['_ch']; R_=G['_rel']; CM=G['_com']; nm_=G['ent_name']
    dec_=lambda w_: w_.decode('utf-8','ignore') if isinstance(w_,(bytes,bytearray)) else str(w_)
    def lab_(c_):
        a_=t2e_.get(dec_(c_.get('A','')),()); cc_=t2e_.get(dec_(c_.get('C','')),()); b_=t2e_.get(dec_(c_.get('B','')),())
        if not a_ or not cc_: return 'outside',set(),None
        best_='unsupported'; hit_=set(); pr_=None
        for x_ in a_:
            for y_ in cc_:
                if x_==y_: continue
                k_=(min(x_,y_),max(x_,y_))
                if k_ in G['_spec']: hit_.add(k_); pr_=k_; best_='TRUE (bridge right)' if any(B_ in b_ for B_,_,h_ in CH[k_] if not h_) else 'TRUE (other bridge)'
                elif k_ in CH and not best_.startswith('TRUE'): best_='true via a hub'; pr_=k_
                elif k_ in R_ and best_ in ('unsupported','named together'): best_='already a direct fact'; pr_=k_
                elif k_ in CM and best_=='unsupported': best_='named together'; pr_=k_
        return best_,hit_,pr_
    cs_=[c_ for c_ in S_.get('conc',[]) if c_.get('A') is not None]
    import collections as _co
    def tally_(L_):
        n_=_co.Counter(); h_=set()
        for c_ in L_:
            l_,hh_,_=lab_(c_); n_[l_]+=1; h_|=hh_
        return n_,h_
    na_,ha_=tally_(cs_); nl_,_=tally_([c_ for c_ in cs_ if not c_.get('freed')])
    inb_=sum(v_ for k_,v_ in na_.items() if k_!='outside'); tr_=sum(v_ for k_,v_ in na_.items() if k_.startswith('TRUE'))
    fmt_=lambda n_: ', '.join(f"{k_} {n_[k_]}" for k_ in ('TRUE (bridge right)','TRUE (other bridge)','true via a hub','already a direct fact','named together','unsupported','outside') if n_[k_])
    print(f"  [inference REAL-TEXT BENCHMARK] conclusions ever {len(cs_)}: {fmt_(na_)} | PRECISION on benchmark entities {tr_}/{inb_} = {tr_/max(1,inb_):.2f} | "
          f"RECALL specific cross-document chains {len(ha_)}/{len(G['_spec'])} = {len(ha_)/max(1,len(G['_spec'])):.3f}, readable ones {len(ha_&G['_read'])}/{len(G['_read'])} | live pool: {fmt_(nl_)}",flush=True)
    k9_=0
    for c_ in cs_[::-1]:
        l_,_,pr_=lab_(c_)
        if l_=='outside' or k9_>=5: continue
        k9_+=1; print(f"    BENCH: {dec_(c_.get('A'))} ~ {dec_(c_.get('C'))} via {dec_(c_.get('B'))} -> {l_}"+(f" [{nm_.get(str(pr_[0]),'?')} / {nm_.get(str(pr_[1]),'?')}]" if pr_ else ''),flush=True)
_RW_PREMW = {'parent': ["{a} is a child of {b}.", "Records show that {a} is a child of {b}.", "{a}, who is a child of {b}, lives nearby.", "Of the family, {a} is a child of {b}.",
                         "Everyone knows {a} is a child of {b}.", "Ask anyone and they say {a} is a child of {b}."],
             'mgr': ["{a} is supervised by {b}.", "Records show that {a} is supervised by {b}.", "{a}, who is supervised by {b}, works nearby.", "At the office, {a} is supervised by {b}.",
                     "Everyone knows {a} is supervised by {b}.", "Ask anyone and they say {a} is supervised by {b}."]}   # 21 Nov kra28 (inf_rule_world_premw): premise wordings (no ':' or ' > ' - the chain readers rewrite those)
_RW_REL = {'parent': "{a} is a child of {b}.", 'grand': "{a} is a grandchild of {b}.", 'mgr': "{a} is supervised by {b}.", 'skip': "{a} is overseen by {b}."}
def inf_rule_world(cfg):
    """RULE WORLD (11 Nov; inf_rule_world = N families and N org charts, on by default): planted facts that OBEY composition rules, beside the
    arbitrary probe chains (whose chains obey none). Family: a root, 2 children, 4 grandchildren - 'X is a child of Y' for every child, and
    'X is a grandchild of Z' for HALF the grandchildren (by a hash of the name); the other half is never planted (held out: only the rule
    grandchild = child o child can give it). Org chart: the same shape with 'X is supervised by Y' and 'X is overseen by Z' (the skip
    level). Each family / chart in one domain. Not probe chains: the probe readouts are unchanged; the RULE readouts use _INF['rulew']."""
    if _INF.get('rulew') is not None: return _INF['rulew']
    n_ = int(getattr(cfg, 'inf_rule_world', 0)); W_ = {'planted': [], 'held': [], 'parent': {}, 'mgr': {}}
    if n_ <= 0: _INF['rulew'] = W_; return W_
    import zlib
    taken_ = {x_ for c_ in inf_probes(cfg) for x_ in c_['names']}; rs_ = np.random.RandomState(int(cfg.seed) + 6060); nd_ = len(PILE_DOMAINS)
    def nm():
        while True:
            x_ = ''.join(rs_.choice(_INF_SYL, rs_.randint(2, 4))); x_ = x_[0].upper() + x_[1:]
            if int(getattr(cfg, 'inf_probe_rare', 0)) and not any(c9_ in x_.lower() for c9_ in 'qxz'): continue
            if 5 <= len(x_) <= 10 and x_ not in taken_: taken_.add(x_); return x_
    for kind_, r1_, r2_ in (('parent', 'parent', 'grand'), ('mgr', 'mgr', 'skip')):
        for f_ in range(n_):
            d_ = int(rs_.randint(nd_)); root_ = nm(); mids_ = [nm(), nm()]; leaves_ = [(m_, nm()) for m_ in mids_ for _ in range(2)]
            for m_ in mids_: W_['planted'].append((d_, _RW_REL[r1_].format(a=m_, b=root_), r1_, m_, root_)); W_[kind_][m_] = root_
            pure_ = float(getattr(cfg, 'inf_rule_world_pure', 0.0)) > 0 and zlib.crc32(('pure|' + root_).encode()) % 1000 < float(getattr(cfg, 'inf_rule_world_pure', 0.0)) * 1000
            for m_, l_ in leaves_:                                             # 18 Nov PURE families (inf_rule_world_pure): NO composite planted for any of
                W_['planted'].append((d_, _RW_REL[r1_].format(a=l_, b=m_), r1_, l_, m_)); W_[kind_][l_] = m_   #   their leaves, so a composite about them can
                rec_ = (d_, _RW_REL[r2_].format(a=l_, b=root_), r2_, l_, root_)                                 #   only come from composing the two hops
                if int(getattr(cfg, 'inf_rule_world_chainplant', 0)) in (2, 3) and not pure_ and not (zlib.crc32(l_.encode()) % 2):   # 21 Nov kra26: the composite with its
                    s1_ = _RW_REL[r1_].format(a=l_, b=m_).rstrip('.')                                                        #   two steps spelled
                    if int(getattr(cfg, 'inf_rule_world_chainplant', 0)) == 3: s1_ = s1_[len(l_) + 1:]                      # 21 Nov kra27: step 1 WITHOUT the subject restated
                    rec_ = (d_, _RW_REL[r2_].format(a=l_, b='').rstrip(' .') + ': ' + s1_ + '; ' + _RW_REL[r1_].format(a=m_, b=root_), r2_, l_, root_)   #   ('X is a grandchild of: is a child of M; M is a child of Z.')
                elif int(getattr(cfg, 'inf_rule_world_chainplant', 0)) and not pure_ and not (zlib.crc32(l_.encode()) % 2):   # 21 Nov kra23 ROUTE B: the PLANTED composite is written
                    rec_ = (d_, _RW_REL[r2_].format(a=l_, b=m_ + ' > ' + root_), r2_, l_, root_)   #   with its bridge, 'X is a grandchild of M > Z.' (synthetic world: chain teaching composes
                                                                                   #   for people never taught, 0.85 with 300 taught; direct teaching never does)
                if pure_: W_.setdefault('pure', set()).add(l_)
                (W_['held'] if (pure_ or zlib.crc32(l_.encode()) % 2) else W_['planted']).append(rec_)
    W_['rel'] = {k_: v_.split('{a} ')[1].split(' {b}')[0] for k_, v_ in _RW_REL.items()}
    if int(getattr(cfg, 'inf_rule_world_chainplant', 0)): _UNITS['chainplant'] = int(getattr(cfg, 'inf_rule_world_chainplant', 0))   # 21 Nov kra23: the reader reads a chain-form composite as the composite itself
    mv_ = float(getattr(cfg, 'inf_rule_world_move', 0.0))
    if mv_ > 0:                                                                # 19 Nov kra9 PREMISE CHANGE (inf_rule_world_move): a share of the leaves whose composite is
        rsm_ = np.random.RandomState(int(cfg.seed) + 6161); W_['moves'] = {}    #   held back MOVE: 'X is a child of M2' is planted in ANOTHER, randomly chosen domain (read
        for kind_, r1_ in (('parent', 'parent'), ('mgr', 'mgr')):              #   later or earlier, or never, depending on the visit order), M2 a middle name of another
            mids_all_ = sorted({v_ for k_, v_ in W_[kind_].items() if v_ in W_[kind_]})   # family of the same kind; the old fact is not withdrawn. W_[kind_] keeps the OLD parent;
            for (d_, s_, k_, l_, C_) in [h_ for h_ in W_['held'] if h_[2] == ('grand' if kind_ == 'parent' else 'skip')]:   # truth after the move is in W_['moves']
                if rsm_.rand() >= mv_: continue
                m0_ = W_[kind_].get(l_); cand_ = [m_ for m_ in mids_all_ if W_[kind_].get(m_) != W_[kind_].get(m0_)]
                if not cand_: continue
                m2_ = cand_[rsm_.randint(len(cand_))]; d2_ = int((d_ + 1 + rsm_.randint(nd_ - 1)) % nd_)
                W_['moves'][l_] = {'kind': kind_, 'd2': d2_, 'old': m0_, 'new': m2_, 'r1': r1_, 'sent': _RW_REL[r1_].format(a=l_, b=m2_),
                                   'C_old': W_[kind_].get(m0_), 'C_new': W_[kind_].get(m2_), 'd': int(d_)}
    _INF['rulew'] = W_; return W_
def _inf_plant_probes(raw,cfg,d,p):
    """insert domain d's probe fact sentences (each inf_plant_k times) at sentence boundaries of its pass-p text"""
    fs_=[]; once_=[]
    for c_ in inf_probes(cfg):
        u_=c_.get('upd') if int(p)>=1 else None
        for j_,(dd_,s_) in enumerate(c_['facts']):
            if u_ and u_['type']=='true' and j_==0: continue                   # the old fact is no longer true
            if dd_==int(d): fs_.extend([s_]*(int(getattr(cfg,'inf_plant_hot_mult',1)) if c_.get('hot') else 1))
        for dd_,s_ in c_.get('extra',[]):
            if dd_==int(d): fs_.append(s_)
        for dd_,s_ in c_.get('vtypo',[]):
            if dd_==int(d): once_.append(s_)
        if u_:
            for dd_,s_ in u_['new']:
                if dd_==int(d): (fs_ if u_['type']=='true' else once_).append(s_)
    nrw_ = 0
    pk_ = max(1, int(getattr(cfg, 'inf_rule_world_premk', 1)))                # 21 Nov kra25: the PREMISES (child of / supervised by) planted pk_ times as often - the
    pw_ = int(getattr(cfg, 'inf_rule_world_premw', 0))                       # 21 Nov kra28 KNOWLEDGE AUGMENTATION OF THE PREMISES: each premise in pw_ wordings
    for dd_, s_, rr_, *rest_ in inf_rule_world(cfg)['planted']:               #   (subject, relation and answer in varied positions and contexts) instead of one
        if dd_ != int(d): continue                                             #   sentence repeated - a fact learned in one wording is keyed on that wording's
        if pw_ > 1 and rr_ in ('parent', 'mgr') and len(rest_) >= 2:          #   state; the synthetic world (4 / 3 wordings) composes through new bridges
            a_, b_ = rest_[0], rest_[1]; T_ = _RW_PREMW[rr_][:pw_]
            ss_ = [T_[j_ % len(T_)].format(a=a_, b=b_) for j_ in range(max(pk_, len(T_)))]
            ss_ += [f"{a_} > {b_}."] * int(getattr(cfg, 'inf_rule_world_premarrow', 0))   # 22 Nov ARROW PREMISE FRAME: the premise also as 'M > Z.' - the chain's own
            fs_.extend(ss_); nrw_ += len(ss_); continue                        #   step-2 context (synthetic, 150 countries: new-bridge composition 0.49-0.52 -> 0.73-0.81)
        k_ = pk_ if rr_ in ('parent', 'mgr') else 1; fs_.extend([s_] * k_); nrw_ += k_   #   world's second-hop premise is recalled about 0.5-0.7
    for l_, mv_ in (inf_rule_world(cfg).get('moves') or {}).items():          # 19 Nov kra9: the MOVED leaves' new premise, planted in its own domain
        if mv_['d2'] == int(d):                                                # 24 Nov kra52: the new premise planted as often as an ordinary premise (inf_rule_world_movek;
            k9_ = pk_ if int(getattr(cfg, 'inf_rule_world_movek', 0)) else 1   #   kra47-49: planted once, the reader recorded it 0.04-0.05 and route J kept the old fact)
            if int(getattr(cfg, 'inf_rule_world_movek', 0)) >= 2 and pw_ > 1 and mv_['kind'] in _RW_PREMW:   # 24 Nov kra53: EXACTLY as an ordinary premise - in the pw_ wordings
                T_ = _RW_PREMW[mv_['kind']][:pw_]; a_, b_ = mv_['sent'].split(' is a child of ' if mv_['kind'] == 'parent' else ' is supervised by ')   #   and the arrow frame (kra52 GPU:
                b_ = b_.rstrip('.'); ss_ = [T_[j_ % len(T_)].format(a=a_, b=b_) for j_ in range(max(pk_, len(T_)))]   #   3 copies of one wording against the old premise's 8
                ss_ += [f"{a_} > {b_}."] * int(getattr(cfg, 'inf_rule_world_premarrow', 0)); fs_.extend(ss_); nrw_ += len(ss_); continue   #   varied ones: recorded 0.00-0.03)
            fs_.extend([mv_['sent']] * k9_); nrw_ += k9_
    if int(getattr(cfg, 'inf_mquake', 0)) > 0:                                # 26 Nov MQuAKE PORT (inference/mquake.py): its world facts, old values and edits
        from platypus.inference.mquake import mq_sentences
        mq_ = mq_sentences(cfg, int(d), int(p)); fs_.extend(mq_); nrw_ += len(mq_)
    if not fs_ and not once_: return raw
    b_=bytes(raw); rs_=np.random.RandomState(9000+97*int(d)+int(p)); cuts=[m_.end() for m_ in _re_inf.finditer(rb'[.!?] (?=[A-Z])',b_)]
    if len(cuts)<2: return raw
    ins=sorted([(int(cuts[rs_.randint(len(cuts))]),s_) for s_ in fs_ for _ in range(int(cfg.inf_plant_k))]+[(int(cuts[rs_.randint(len(cuts))]),s_) for s_ in once_]); out=bytearray(); j_=0
    for c_,s_ in ins: out+=b_[j_:c_]+s_.encode('latin-1')+b' '; j_=c_
    out+=b_[j_:]
    print(f"  [inference] domain {d} pass {p}: {len(ins)} probe fact sentences planted ({len(fs_)} facts" + (f", of them {nrw_} RULE WORLD facts" if nrw_ else "") + ")")
    return bytes(out)

# names this module uses at run time from modules that load after it; platypus/__init__.py links them once every module is loaded
_LATE = {
    '_INF_PARA': 'platypus.inference.qtime',
}
