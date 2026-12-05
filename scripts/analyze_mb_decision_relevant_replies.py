"""Measure prediction changes on common public states where revealing the enemy order changed our move."""
import numpy as np

import audit_mb_roster_forecast_residual as calibrated
import mb_reply_information as oracle

study,data,league = calibrated.study,calibrated.data,calibrated.league


def read_rows():
    result=[]
    for fixture in data.fixture_bank():
        if not fixture["validation"]:continue
        for rep in (0,1):
            source=data.load_gzip(data.filename(fixture,rep))
            audit=data.read(calibrated.dest(fixture,rep))
            game=data.read(oracle.filename(fixture,rep))
            assert source["sim"]==game["sim"]==audit["sim"]
            assert source["lineup"]==game["lineup"]==audit["lineup"]
            assert source["opponent_lineup"]==game["opponent_lineup"]==audit["opp_lineup"]
            first=game["first_changed_request"]
            public,informed=game["trials"]
            assert len(source["rows"])==len(audit["rows"])
            for row, measured in zip(source["rows"],audit["rows"],strict=True):
                n=row["request"]
                if first is not None and n>first:continue
                left,right=public["actions"][n],informed["actions"][n]
                assert left["opposing_order"]==right["opposing_order"]==row["order"]
                assert left["action"]==row["actor"]
                delta=left["action"]!=right["action"]
                assert delta==(first==n)
                result.append(dict(index=fixture["index"],rep=rep,sim=game["sim"],request=n,turn=row["turn"],
                         op=fixture["op"],first_change=delta,**measured))
    return result


def subset(rows,flag):
    rows=[r for r in rows if r["first_change"]==flag]
    grouped={}
    for r in rows:
        group=grouped.setdefault(r["index"],np.zeros(6))
        group += [*r["loss"],*r["correct"],int(r["supported"]),1]
    x=np.array(list(grouped.values()))
    rng=np.random.default_rng(811931+flag)
    def metrics(y):return y[...,:4]/y[...,[4,4,5,5]]
    mean=metrics(x.sum(0))
    boot=metrics(x[rng.integers(len(x),size=(24000,len(x)))].sum(1))
    delta=boot[:,[1,3]]-boot[:,[0,2]]
    return dict(n=len(rows),fixtures=len(grouped),supported=int(x[:,4].sum()),metrics=mean.tolist(),
                interval=np.quantile(delta,[.025,.975],0).T.tolist())


if __name__=="__main__":
    data.init()
    rows=read_rows()
    parts={n:subset(rows,k) for k,n in enumerate(("unchanged","first_change"))}
    league.write_locked(study.OUT/"decision-relevance.json",dict(subgroups=parts,rows=rows))
    md=["# Did forecasts improve on turns where knowing the opposing order changed our move?", "",
        "Two archived games shared each original trajectory until a diagnostic planner first chose a different allied pair after seeing the opposing player's committed order. At those common positions, compare the two legal public forecasts with the deployed learned reply correction. This uses the historical contextual planner to identify sensitive turns. The deployed forecasts receive only the player's normal information.", "",
        "| Matched positions | Decisions / fixtures | Alphabetical accuracy | Six-order accuracy | Change, points [paired 95%] | Supported negative log likelihood, old → new |",
        "|---|---:|---:|---:|---:|---:|"]
    for key,title in (("first_change","Revealing the reply changed the allied pair"),("unchanged","Earlier or never changed")):
        r=parts[key];l0,l1,a0,a1=r["metrics"];lo,hi=r["interval"][1]
        md.append(f"| {title} | {r['n']} / {r['fixtures']} | {a0:.2%} | {a1:.2%} | {100*(a1-a0):+.2f} [{100*lo:+.2f}, {100*hi:+.2f}] | {l0:.3f} → {l1:.3f} |")
    md+=["","Later turns on diverged trajectories are excluded. These descriptive subgroup rates pool decisions within each group and resample roster fixtures. Identification as a sensitive turn depends on the historical planner and the single realized enemy command.", "",
         "[Per-decision results](decision-relevance.json) · [Paired forecasts](adjusted-forecast.md) · [Original informed-planner experiment](../sketch5-mb-reply-information/README.md)"]
    (study.OUT/"decision-relevance.md").write_text("\n".join(md)+"\n")
    print(parts,flush=True)

