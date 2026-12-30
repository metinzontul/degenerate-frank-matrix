"""Step 1: select and download real nonsymmetric matrices from SuiteSparse.

Manual fallback: put the Matrix Market .tar.gz files in dataset/suitesparse/raw
and run with --offline; every archive found there is then used.
"""
import csv, time
import pandas as pd, requests
import common as C

URL = "https://sparse.tamu.edu"
# Used only when the index cannot be read.
FALLBACK = [("HB", "west0067"), ("HB", "west0132"), ("HB", "gre_115"),
            ("Bai", "olm100"), ("Bai", "ck104"), ("Bai", "bwm200")]


def get(url, log, tries=4):
    for k in range(tries):
        try:
            r = requests.get(url, timeout=90, headers={"User-Agent": "dfm-benchmark/1.0"})
            r.raise_for_status()
            return r.content
        except requests.RequestException as e:
            log.warning("try %d failed for %s: %s", k + 1, url, e)
            time.sleep(2 * (k + 1))
    return None


def read_index(text, s):
    """Columns: group,name,rows,cols,nnz,real,binary,2d3d,spd,psym,nsym,kind,..."""
    rows = []
    for r in list(csv.reader(text.splitlines()))[2:]:
        if len(r) < 12:
            continue
        n, m = int(r[2]), int(r[3])
        nsym = float(r[10])
        if n == m and s["n_min"] <= n <= s["n_max"] and int(r[5]) == 1 \
                and nsym <= s["nsym_max"]:
            rows.append(dict(group=r[0], name=r[1], n=n, nnz=int(r[4]),
                             binary=int(r[6]), nsym=nsym, kind=r[11]))
    df = pd.DataFrame(rows)
    # One kind can dominate (graph sequences). Take kinds in turn for diversity.
    df = df.sort_values(["kind", "n", "group", "name"])
    df["turn"] = df.groupby("kind").cumcount()
    df = df.sort_values(["turn", "kind"]).drop(columns="turn")
    return df.head(s["max_matrices"]).reset_index(drop=True), len(rows)


def main():
    args, cfg, paths, log = C.start(
        "01_download", lambda p: p.add_argument("--offline", action="store_true"))
    if args.offline:
        df = pd.DataFrame([dict(group=f.name.split("__")[0] if "__" in f.name else "manual",
                                name=f.name.replace(".tar.gz", "").split("__")[-1],
                                file=f.name) for f in sorted(C.SS_RAW.glob("*.tar.gz"))])
    else:
        idx = C.DATA / "suitesparse" / "ssstats.csv"
        if args.force or not idx.exists():
            raw = get(f"{URL}/files/ssstats.csv", log)
            if raw:
                idx.write_bytes(raw)
        if idx.exists():
            df, total = read_index(idx.read_text(encoding="utf-8", errors="replace"),
                                   cfg["suitesparse"])
            log.info("%d matrices satisfy the criteria, %d selected", total, len(df))
        else:
            log.error("Index not available; using the short fallback list")
            df = pd.DataFrame(FALLBACK, columns=["group", "name"])
        files = []
        for g, name in zip(df.group, df.name):
            f = C.SS_RAW / f"{g}__{name}.tar.gz"
            if args.force or not f.exists():
                data = get(f"{URL}/MM/{g}/{name}.tar.gz", log)
                if data:
                    f.write_bytes(data)
                time.sleep(0.3)
            files.append(f.name if f.exists() else "")
        df["file"] = files
    if df.empty or not (df.file != "").any():
        raise SystemExit("No real matrix available. See README, section 'Manual download'.")
    df["sha256"] = [C.sha256(C.SS_RAW / f) if f else "" for f in df.file]
    C.write_csv(df, C.SS_META)
    log.info("downloaded %d of %d matrices", (df.file != "").sum(), len(df))


if __name__ == "__main__":
    main()
