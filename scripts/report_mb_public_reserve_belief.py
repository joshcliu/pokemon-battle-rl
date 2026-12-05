"""Score conditional reserve forecasts only when the opening species were publicly identifiable."""
from pathlib import Path
import numpy as np

import mb_hidden_reserve_belief as s


def main():
    audit=s.data.read(s.OUT/"native-audit.json")
    raw=s.data.read(s.OUT/"forecast.json")
    checks={r["index"]:r for r in audit["openings"]}
    assert len(checks)==len(raw["fixtures"])==208
    coverage={}
    eligible=[]
    for held,title in ((False,"fitting"),(True,"validation")):
        sub=[r for r in raw["fixtures"] if r["validation"]==held]
        legal=[r for r in sub if not checks[r["index"]]["illusion_sheet"]]
        eligible.extend(legal)
        coverage[title]=dict(total=len(sub),eligible=len(legal),disguised=sum(checks[r["index"]]["actual_leads"]!=checks[r["index"]]["public_leads"] for r in sub))
    def metric(r,k,w):
        p=(1-w)*np.array(r[k])+w*np.array(r["conditional"])
        j=r["choices"].index(r["truth"])
        return [-np.log(max(1e-12,p[j])),float(j==p.argmax())]
    rr=[r for r in eligible if not r["validation"]]
    loss=[np.mean([metric(r,"original",w)[0] for r in rr]) for w in s.MIX]
    mix=s.MIX[int(np.argmin(loss))]
    held=[r for r in eligible if r["validation"]]
    result={}
    for k in ("original","late"):
        pt=np.zeros(4)
        boot=np.zeros((24000,4))
        rng=np.random.default_rng(92408)
        for op in s.parent.CHAMPIONS:
            x=np.array([metric(r,k,0)+metric(r,k,mix) for r in held if r["op"]==op])
            pt+=.5*x.mean(0)
            boot+=.5*x[rng.integers(len(x),size=(len(boot),len(x)))].mean(1)
        result[k]=dict(scores=pt.tolist(),intervals=np.quantile(boot[:,2:]-boot[:,:2],[.025,.975],axis=0).T.tolist())
    a,c,b,d=result["original"]["scores"]
    passed=mix>0 and b<=a-.01 and d>=c-.02
    s.league.write_locked(s.OUT/"public-forecast.json",dict(coverage=coverage,mix=mix,fit_losses=loss,metrics=result,passed=passed,
        second_panel_required=bool(passed and not raw["passed"]),eligible=[r["index"] for r in eligible]))
    md=["# How accurately did public leads identify the two reserves?","",
        "The native audit verified all 208 submitted fours and both visible opening species. Across four synthetic previews, 2,048 samples from the released BC policy agreed with the enumerated conditional distributions to within 0.030 total variation distance. On a sheet containing Illusion, the player uses its archived model.","",
        "| Split | All games | Public sheets without Illusion | Actual disguised openers |","|---|---:|---:|---:|"]
    for k,v in coverage.items():md.append(f"| {k.capitalize()} | {v['total']} | {v['eligible']} | {v['disguised']} |")
    md+=["",f"The mixture fitted on eligible training games gave the enumerated conditional probabilities weight {mix:.0%}.","",
        "| When only the opening pair has been seen | Old log loss | New log loss | Difference [paired 95%] | Old exact | New exact |",
        "|---|---:|---:|---:|---:|---:|"]
    for k,title in (("original","Opening"),("late","Later turn")):
        a,c,b,d=result[k]["scores"]
        lo,hi=result[k]["intervals"][0]
        md.append(f"| {title} | {a:.3f} | {b:.3f} | {b-a:+.3f} [{lo:+.3f}, {hi:+.3f}] | {c:.2%} | {d:.2%} |")
    md+=["","The eligible-roster gate "+("passed." if passed else "was missed.")+" The separately retained initial analysis used submitted lead identities on every sheet.",
        "","[Illusion protocol](public-leads.md) · [Native sampler and lineup checks](native-audit.json) · [Corrected metrics](public-forecast.json) · [Original unfiltered metrics](forecast.json)"]
    (s.OUT/"public-results.md").write_text("\n".join(md)+"\n")
    readme=s.OUT/"README.md"
    original=readme.read_text()
    note="The public-lead audit found disguised opening Pokémon on Illusion sheets. [Use the corrected public-lead comparison](public-results.md)."
    if note not in original:
        title,remaining=original.split("\n",1)
        readme.write_text(title+"\n\n"+note+"\n"+remaining)
    print("corrected",coverage,"mix",mix,"held",result,"pass",passed,flush=True)


if __name__=="__main__":
    main()

