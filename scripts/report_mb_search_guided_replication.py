"""Independently recompute the replicated proposer effect across two prospective panels."""
from pathlib import Path

import numpy as np

import mb_search_guided_heads as guided

heads,data,league=guided.heads,guided.data,guided.league
OUT=guided.OUT


def main():
    panels=[(heads.OUT,heads.ARMS,heads.study.SHORT),(OUT,guided.ARMS,guided.SEP)]
    weights=data.read(league.OUT/"weights.json")["weights"]
    rng=np.random.default_rng(491822)
    stats={};groups=[];changes=np.zeros(24000);mean=0.
    for folder,arms,arm in panels:
        manifest=data.read(folder/"inputs.json")
        result=data.read(folder/"selection.json")
        fixtures=result["fixtures"]
        assert len(fixtures)==128 and len(manifest["matrix"])==128
        gp={tuple(sorted((r["own"],r["foe"]))) for r in fixtures};groups.append(gp)
        measure=[];boot=np.zeros(len(changes));point=0.
        for f,meta in zip(fixtures,manifest["matrix"],strict=True):
            assert all(f[k]==v for k,v in meta.items())
            for i,a in enumerate(arms):
                g=data.read(data.ROOT/"runs"/folder.name/"games"/a/f"{f['index']}-{f['direction']}.json")
                assert all(g[k]==f[k] for k in (*meta,"lineup","opp_lineup"))
                assert g["score"]==f["scores"][i] and g["digest"]==f["digests"][i]
        for op,w in weights.items():
            group=[f for f in fixtures if f["op"]==op]
            pairs=[]
            for key in sorted({r["index"] for r in group}):
                a,b=sorted((r for r in group if r["index"]==key),key=lambda r:r["direction"])
                assert (a["own"],a["foe"],a["seed"])==(b["foe"],b["own"],b["seed"])
                j=arms.index(arm)
                pairs.append(np.mean([r["scores"][j]-r["scores"][0] for r in (a,b)]))
            v=np.asarray(pairs);point+=w*v.mean()
            boot+=w*v[rng.integers(len(v),size=(len(changes),len(v)))].mean(1)
            measure.append(dict(opponent=op,pairs=len(v),delta=float(v.mean())))
        diff=result["paired"][arm+"/"+arms[0]]
        np.testing.assert_allclose(point,diff["delta"],atol=1e-12,rtol=0)
        stats[folder.name]=dict(score=result["scores"][arm],reference=result["scores"][arms[0]],delta=point,
                               interval=diff["interval"],by_opponent=measure)
        changes+=.5*boot;mean+=.5*point
    assert len(groups[0])==len(groups[1])==64 and groups[0].isdisjoint(groups[1])
    lo,hi=np.quantile(changes,[.025,.975]).tolist()
    v=data.read(OUT/"verified.json")
    assert (v["screen"] is None)==(data.read(OUT/"selection.json")["selected"] is None)
    if v["screen"]:
        assert v["screen"]["games"]==640
        assert (v["confirmation"] is not None)==(v["screen"]["weighted_score"]>=.70)
        if v["confirmation"]:assert v["confirmation"]["games"]==1280
    lines=["# Does the separate proposer repeat with frozen search?","",
           "| Panel | Incumbent | Separate proposer | Change, points [paired 95%] |","|---|---:|---:|---:|"]
    for (folder,_,_),label in zip(panels,("Initial 128 games","Independent 128 games"),strict=True):
        r=stats[folder.name];a,b=r["interval"]
        lines.append(f"| {label} | {r['reference']:.2%} | {r['score']:.2%} | {100*r['delta']:+.2f} [{100*a:+.2f}, {100*b:+.2f}] |")
    lines+=["",f"Across the 256 games, the equal-panel weighted effect was {100*mean:+.2f} points [{100*lo:+.2f}, {100*hi:+.2f}]. Each bootstrap draw resampled reciprocal team pairs within opponent and panel. All 128 roster pairings were distinct. The independent panel tests a method selected after the first result; pooling both is descriptive.","",
            "[First team matrix](../"+heads.OUT.name+"/team-matrix.md) · [Independent team matrix](team-matrix.md) · [Prospective replication protocol](protocol.md)"]
    league.write_locked(OUT/"replication.json",dict(panels=stats,delta=mean,interval=[lo,hi],fixtures=256))
    (OUT/"replication.md").write_text("\n".join(lines)+"\n");print("\n".join(lines),flush=True)


if __name__=="__main__":main()

