"""Collect the files that are not in Git into one archive for a data repository (Zenodo).

Usage: python pack_data.py        ->  DFM_data.zip in the project folder
Extracting the archive in the project folder restores everything the report steps read.
"""
import hashlib, zipfile
import common as C

README = """Data for "Degenerate Frank Matrices and Eigenvalue Error Diagnostics"
(H. Gökbaş, M. Zontul, B. Kuloğlu, S. Karateke, F. Yıldırım)

Extract this archive in the root folder of the code repository. Then steps 04, 05, 06, 09, 10, 13 and 16
rebuild all processed results, tables and figures without a new eigenvalue computation.

dataset/manifest.csv        list of the matrices of the first experiment
dataset/matrices/           test matrices as dense NumPy arrays
dataset/references/         reference eigenvalues from multiple-precision computation
results/raw/                computed spectra, timings, environment and manifests

The test matrices whose identifiers belong to the SuiteSparse Matrix Collection were converted from
the original files (https://sparse.tamu.edu, license CC BY 4.0) to dense arrays. Please cite: T. A. Davis and Y. Hu, The University of
Florida Sparse Matrix Collection, ACM Transactions on Mathematical Software 38(1), 2011, 1:1-1:25.

SHA256SUMS.txt contains a checksum for every file.
"""


def main():
    files = [C.MANIFEST] + [p for d in (C.MATS, C.REFS, C.ROOT / "results" / "raw")
                            for p in sorted(d.rglob("*")) if p.is_file() and ".tmp" not in p.name]
    out, sums = C.ROOT / "DFM_data.zip", []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in files:
            data, name = p.read_bytes(), p.relative_to(C.ROOT).as_posix()
            z.writestr(name, data)
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
        z.writestr("DATA_README.txt", README)
        z.writestr("SHA256SUMS.txt", "\n".join(sums) + "\n")
    with zipfile.ZipFile(out) as z:
        bad = z.testzip()
    print(f"{out}: {len(files)} files, {out.stat().st_size / 1e6:.1f} MB, damaged: {bad}")


if __name__ == "__main__":
    main()
