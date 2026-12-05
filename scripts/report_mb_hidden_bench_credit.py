"""Verify the complete raw branch bank and publish its cross-world analysis."""
import measure_mb_hidden_bench_credit as study


def main():
    data=study.data
    lock=data.read(study.OUT/"inputs.json")
    assert all(data.league.v1.filehash(data.league.ROOT/p)==h for p,h in lock["hashes"].items())
    results={}
    for i in study.fixtures():
        for world in ("native","alternative"):
            for d in range(4):
                p=study.RUN/"terminal"/f"{i}-{world}-{d}.json"
                row=data.read(p)
                assert (row["index"],row["world"],row["draw"])==(i,world,d)
                assert len(row["score"])==4 and all(v in (0,.5,1) for v in row["score"])
                results[p.name]=data.league.v1.filehash(p)
    assert len(results)==160 and len(list((study.RUN/"terminal").glob("*.json")))==160
    study.report()
    data.league.v1.save(study.OUT/"verified.json",dict(raw_hashes=results,terminal_games=640,
          collector_status=int((study.RUN/"terminal.status").read_text()),
          report_sha256=data.league.v1.filehash(study.OUT/"results.json"),
          recovery="All raw continuations completed before the original summary hit a Python name collision. Rebuilt the summary from the verified files."))


if __name__=="__main__":
    main()

