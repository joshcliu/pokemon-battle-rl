"""Verify informed forecast coverage and count no-search fallbacks for every measured branch."""
import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch

import mb_crossed_reply_information as check


def audit(r):
    i=r["index"]
    saved=check.data.read(check.file(i))
    path=check.RUN/"world-audit"/f"{i}.json"
    if path.exists():return
    plan=check.data.ORIGINAL_PLANNER
    capture=[]
    def measured(*args):
        item=plan(*args)
        capture.append(dict(searched=item["ids"] is not None,worlds=item["worlds"]))
        return item
    def verify(dest,item):
        assert dest==path and item==saved
    with patch.object(check,"file",lambda _:path),patch.object(check.data,"ORIGINAL_PLANNER",measured),patch.object(check.league.v1,"save",verify):
        check.collect(r)
    assert len(capture)==2*len(saved["rows"])
    out=[]
    for k,row in enumerate(saved["rows"]):
        public,teacher=capture[2*k:2*k+2]
        assert public["searched"]
        out.append(dict(index=i,key=row["key"],held=row["held"],simultaneous=row["command"] is not None,
                        public=public,informed=teacher,used=row["used"],offered=row["offered"]))
    check.league.write_locked(path,out)


def main(jobs):
    rows=check.study.fixtures()
    with ProcessPoolExecutor(jobs,mp_context=multiprocessing.get_context("spawn"),initializer=check.study.initialize) as pool:
        list(pool.map(audit,rows))
    all_rows=[item for r in rows for item in check.data.read(check.RUN/"world-audit"/f"{r['index']}.json")]
    summary={}
    for label,flag in (("fitting",False),("validation",True)):
        part=[r for r in all_rows if r["held"]==flag]
        summary[label]=dict(boards=len(part),no_simultaneous_order=sum(not r["simultaneous"] for r in part),
             informed_fallbacks=sum(not r["informed"]["searched"] for r in part),
             used=sum(r["used"] for r in part),offered=sum(r["offered"] for r in part))
    check.league.write_locked(check.OUT/"world-audit.json",dict(summary=summary,boards=all_rows))
    p=check.OUT/"README.md";md=p.read_text()
    entry=summary["validation"]
    paragraph=f"On the validation set, {entry['no_simultaneous_order']} positions lacked a simultaneous opposing order. The informed planner used its fallback on {entry['informed_fallbacks']} positions and applied the committed order in {entry['used']}/{entry['offered']} eligible hypothetical worlds. [Forecast coverage](world-audit.json)"
    if paragraph not in md:
        assert "[Locked protocol]" in md
        p.write_text(md.replace("[Locked protocol]",paragraph+"\n\n[Locked protocol]"))
    print(summary,flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--jobs",type=int,default=24)
    main(ap.parse_args().jobs)

