import itertools, os, urllib.request
from concurrent.futures import ThreadPoolExecutor

PIECES = ["Q", "R", "B", "N", "P"]
RANK = {p: i for i, p in enumerate(PIECES)}

def gen_syzygy_names():
    names = []
    multisets = {k: list(itertools.combinations_with_replacement(PIECES, k)) for k in range(4)}
    for total in (3, 4, 5):
        for w in range(2, total):
            b = total - w
            if w < b:
                continue
            for wm in multisets[w - 1]:
                for bm in multisets[b - 1]:
                    if w == b and tuple(RANK[x] for x in wm) > tuple(RANK[x] for x in bm):
                        continue
                    names.append("K" + "".join(wm) + "vK" + "".join(bm))
    return sorted(names)

MIRRORS = [
    ("https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl/", "https://tablebase.lichess.ovh/tables/standard/3-4-5-dtz/"),
    ("https://tablebase.lichess.ovh/tables/standard/3-4-5/", "https://tablebase.lichess.ovh/tables/standard/3-4-5/"),
    ("https://tablebase.sesse.net/syzygy/3-4-5/", "https://tablebase.sesse.net/syzygy/3-4-5/"),
]

def check_url(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}, method="HEAD")
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status == 200
    except Exception:
        return False

wdl_base = dtz_base = None
for wb, db in MIRRORS:
    if check_url(wb + "KQvK.rtbw") and check_url(db + "KQvK.rtbz"):
        wdl_base, dtz_base = wb, db
        break
assert wdl_base is not None, "Nessun mirror Syzygy raggiungibile!"
print(f"[SYZYGY] Mirror attivo: {wdl_base}")

os.makedirs("syzygy_5", exist_ok=True)
names = gen_syzygy_names()
tasks = [(wdl_base + n + ".rtbw", os.path.join("syzygy_5", n + ".rtbw")) for n in names] + \
        [(dtz_base + n + ".rtbz", os.path.join("syzygy_5", n + ".rtbz")) for n in names]

def download_one(item):
    url, dst = item
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return True
    for _ in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp, open(dst + ".tmp", "wb") as out:
                out.write(resp.read())
            os.replace(dst + ".tmp", dst)
            return True
        except Exception:
            pass
    return False

done = 0
with ThreadPoolExecutor(max_workers=8) as ex:
    for ok in ex.map(download_one, tasks):
        done += int(ok)
        print(f"  Scaricati {done}/{len(tasks)} file...", end="\r", flush=True)
print(f"\n[OK] Syzygy 3-4-5 complete: {done}/{len(tasks)} file in syzygy_5/")
