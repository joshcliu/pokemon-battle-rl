"""Check the isolated simulator against each seed's already collected openings."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
import mb_contextual_move_credit as st

data,OUT,RUN=st.data,st.OUT,st.RUN


def again(r):
    dest=RUN/"replayed"/f"{r['index']}.pkl.gz"
    old=data.load_gzip(st.rootfile(r["index"]))
    with patch.object(st,"rootfile",lambda i:dest):
        st.play(r)
    new=data.load_gzip(dest)
    assert all(old[k]==new[k] for k in ("row","reward","offers"))
    a,b=old["board"],new["board"]
    assert (a is None)==(b is None)
    if a is not None:
        assert all(a[k]==b[k] for k in ("digest","turn","frame","actions","prefix"))
        for k in ("public","latent","prior"):
            np.testing.assert_allclose(a[k],b[k],atol=1e-6,rtol=1e-6)


def main():
    cfg=data.read(OUT/"inputs.json")
    ref=Path(st.__file__)
    reg=OUT/"registered-source"/ref.name
    assert st.league.v1.filehash(reg)==cfg["hashes"][str(ref.relative_to(data.ROOT))]
    old=reg.read_text()
    a='    i=row["index"]\n    m=data.Match()\n'
    assert old.count(a)==1 and ref.read_text()==old.replace(a,a.replace("Match()","Match(independent=True)"))
    rows=[r for r in cfg["training"]+cfg["held"] if st.rootfile(r["index"]).exists()]
    selected={}
    for r in rows:
        selected.setdefault((r["seed"],r["op"]),r)
    # Initially completed workers can cover only early strata in the sequential producer.
    keep=list(selected.values())
    for r in rows:
        if r not in keep and len(keep)<20:keep.append(r)
    keep=keep[:20]
    assert len(keep)==20
    st.s.old.exp.pool(again,keep,12)
    st.league.write_locked(OUT/"rollin-repair.json",dict(registered=st.league.v1.filehash(reg),executed=st.league.v1.filehash(ref),
        initial=len(rows),verified=[r["index"] for r in keep],reason="The collector now owns the simulator it closes."))


if __name__=="__main__":
    data.init();main()

