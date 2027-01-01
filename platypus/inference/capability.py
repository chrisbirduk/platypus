"""1 Jan 2027 kra206c CAPABILITY SCORECARD (readout only): what the model can actually DO, one line per visit, gathered from the readouts
that measure it (user, 31 Dec: 'Our focus should be on what the model can actually do').
  who's who          name control of the referent minimal pairs (share whose object prediction follows who is meant; 0.50 = chance)
  pronouns           the same for pronoun subjects
  read chains found  of the probe two-hop chains whose BOTH links have been read, the share the system found (a stored conclusion)
  backed answers     of those, the share answered right with a stored conclusion backing the answer; and accuracy when backed
  three-hop          of the probe three-hop chains with all three links read, the share whose end-to-end conclusion exists
  edits, multi-hop   MQuAKE port, the trunk's own hops after the edit was read: new answer / stale answer
  false passes       conclusions the replay gate passed that the probe truth says are false (this sleep)"""
_CAP = {}


def cap_set(k, v):
    _CAP[k] = v


def cap_report(tag):
    if not _CAP: return
    f = lambda k, fmt='{:.2f}': (fmt.format(_CAP[k]) if isinstance(_CAP.get(k), (int, float)) else (_CAP.get(k) if _CAP.get(k) is not None else '-'))
    print(f"  [CAPABILITY SCORECARD | {tag}] (kra206c) who's who {f('who')} | pronouns {f('pronoun')} | read chains found {f('found_read')} ({f('n_read', '{}')} with both links read) | "
          f"backed answers {f('backed_read')} of them, accuracy when backed {f('backed_acc')} | three-hop found {f('three_found')} ({f('n_three', '{}')} with all links read) | "
          f"edits multi-hop new {f('mq_new')} / stale {f('mq_old')} | MQuAKE official-style new {f('mq_off_new')} / stale {f('mq_off_old')} | false passes this sleep {f('false_pass', '{}')} (common bridge {f('false_pass_common', '{}')}) | links never read: across sentences {f('unread_xsent')}, another name form {f('unread_alias')}", flush=True)
    _CAP.clear()
