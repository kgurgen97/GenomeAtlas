import subprocess, json, time, os, sys, concurrent.futures as ft
from pathlib import Path

ids = sorted(set(int(l.split()[0]) for l in open("mentions.tsv")))
print("ids", len(ids), flush=True)
Path("years").mkdir(exist_ok=True)


def get(i):
    group = ids[i : i + 450]
    f = Path("years/" + str(i))
    if f.exists() and f.read_text().splitlines()[0] == str(group):
        return
    url = "https://icite.od.nih.gov/api/pubs?pmids=" + ",".join(map(str, group)) + "&fl=pmid,year"
    for j in range(4):
        try:
            s = subprocess.check_output(["curl", "-fsSL", "--max-time", "30", url])
            v = json.loads(s)["data"]
            assert len(v) > len(group) * 0.60
            f.write_text(
                str(group)
                + "\n"
                + "".join(str(x["pmid"]) + " " + str(x["year"]) + "\n" for x in v if x.get("year"))
            )
            time.sleep(0.65)
            return
        except Exception as ex:
            print(i, str(ex)[:45], flush=True)
            time.sleep(3 * (1 + j))
    raise RuntimeError(i)


with ft.ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(get, range(0, len(ids), 450)))
with open("years.tsv", "w") as out:
    for i in range(0, len(ids), 450):
        out.writelines(open("years/" + str(i)).readlines()[1:])
