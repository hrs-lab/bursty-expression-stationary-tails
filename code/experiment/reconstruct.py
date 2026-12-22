"""Construct paired yeast fields by spatial matching and validate against the marginal count files.
Inputs are public archive members, never code from the archive.
"""

import numpy as np
from PIL import Image
from pathlib import Path
import csv, io, zipfile, hashlib
from collections import Counter
from openpyxl import load_workbook
from fetch import get_data

base = Path(__file__).resolve().parent


def put(name, rows):
    with (base / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mouse(src):
    z = zipfile.ZipFile(src)
    book = z.read(next(n for n in z.namelist() if n.endswith("/DATA/DataMerged_Npas4.xlsx")))
    assert (
        hashlib.sha256(book).hexdigest()
        == "d5d950480f5e639286351af15fa293b1701439216f9f871239f316d4d2a3ef9b"
    )
    rows = []
    for w in load_workbook(io.BytesIO(book), data_only=True):
        x = list(w.values)
        assert x[1] == ("TS1", "TS2", "mRNA")
        data = np.array(x[2:], float)
        lines = z.read(
            next(n for n in z.namelist() if n.endswith("_t%d_List.txt" % int(w.title[1:])))
        )
        listed = np.loadtxt(
            lines.decode("utf-16" if lines.startswith(b"\xff\xfe") else "utf-8-sig").splitlines()
        )
        assert np.allclose(data, listed, rtol=0, atol=0.00501) and (data >= 0).all()
        for row, (a, b, y) in enumerate(data, 3):
            assert y == int(y)
            rows.append(
                dict(
                    minute=int(w.title[1:]),
                    excel_row=row,
                    mRNA=int(y),
                    TS1=a,
                    TS2=b,
                    active_sites=int(a > 0) + int(b > 0),
                )
            )
    put("npas4_cells.csv", rows)
    print("Npas4 validated", Counter(r["minute"] for r in rows))


def segmentation(z, name):
    img = np.array(Image.open(io.BytesIO(z.read(name))))
    assert img.ndim == 2 and img.shape == (2048, 2048)
    assert img.max() < 32768
    return img


def spot(x):
    return np.loadtxt(io.BytesIO(x), ndmin=2)


def yeast(src):
    z = zipfile.ZipFile(src)
    names = set(z.namelist())
    cells = []
    fields = []
    checks = []
    for d in range(1, 5):
        root = "smFISH_PP7-GAL10/"
        suf = "/Dataset#%d/" % d
        loc = root + "SpotLocalizationFiles" + suf
        g1 = root + "nascentAnalysis/G1cells" + suf
        cc = root + "matureAnalysis/G1cells" + suf
        nm = root + "nascentAnalysis/merged" + suf

        def one(folder, pattern):
            [n] = [n for n in names if n.startswith(folder) and n.endswith(pattern)]
            return z.read(n)

        calib = float(spot(one(g1, "_cyto_normalization_value_cy3.txt"))[0, 0])
        reference = spot(one(cc, "_cellular_count_cy3.txt")).ravel().astype(int)
        published = spot(one(g1, "_normalized_intensity_brightest_txpnsite_cy3.txt")).ravel()
        cnt = []
        global_nuc = []
        total = 0
        for txt in sorted(
            n for n in names if n.startswith(loc) and n.endswith("_loc_results_cy3.txt")
        ):
            fld = txt[len(loc) : -len("_loc_results_cy3.txt")]
            nmask = segmentation(z, g1 + fld + "_max_nucleus_mask_threshold.tiff")
            cmask = segmentation(z, cc + fld + "_max_cell_mask_threshold.tif")
            allmask = segmentation(z, nm + fld + "_max_nucleus_mask.tiff")
            v = spot(z.read(txt))
            assert v.shape[1] == 9
            x, y = np.rint(v[:, 1:3]).astype(int).T
            assert min(x.min(), y.min()) >= 0 and max(x.max(), y.max()) < 2048
            c, n, an = cmask[y, x], nmask[y, x], allmask[y, x]
            assert np.all(allmask[nmask > 0] > 0)
            # Nuclear label IDs need not equal whole-cell IDs between pipelines.
            # Require reciprocal best overlap and quantify nucleus containment.
            ca = np.bincount(cmask.ravel())
            na = np.bincount(nmask.ravel())
            nlabels = np.where(na[1:] > 0)[0] + 1
            sel = nmask > 0
            overlap = np.bincount(
                nmask[sel].astype("int64") * len(ca) + cmask[sel], minlength=len(na) * len(ca)
            ).reshape(len(na), len(ca))
            ov = overlap.copy()
            ov[:, 0] = 0
            whole = np.bincount(c, minlength=len(ca))
            cnt.extend(whole[1:][whole[1:] > 0].tolist())
            fit = v[:, -1] > 0
            # Whole-cell region outside any nuclear mask, including non-G1.
            cyto = np.bincount(c[an == 0], minlength=len(ca))
            cyto_fit = np.bincount(c[(an == 0) & fit], minlength=len(ca))
            tot_nuc = np.bincount(n, minlength=len(na))
            get_max = np.zeros(len(na))
            np.maximum.at(get_max, n, v[:, 0])
            success = np.zeros(len(na))
            np.maximum.at(success, n[fit], v[fit, 0])
            peaks = get_max / calib
            field_paired = 0
            for j in nlabels:
                total += 1

                if get_max[j] > 0:
                    global_nuc.append(peaks[j])
                h = ov[j].argmax()
                if h == 0 or j != ov[:, h].argmax():
                    continue
                frac = float(ov[j, h]) / na[j]
                locs = n == j
                best_ok = int(get_max[j] == success[j])
                field_paired += 1
                cells.append(
                    dict(
                        dataset=d,
                        field=fld,
                        nucleus_id=j,
                        cell_id=h,
                        contain=round(frac, 9),
                        cell_area=ca[h],
                        nuc_area=na[j],
                        all_spots=whole[h],
                        cyto=cyto[h],
                        cyto_fit=cyto_fit[h],
                        nuclear=tot_nuc[j],
                        peak_ok=best_ok,
                        peak=round(peaks[j], 8),
                        peak_fit=round(success[j] / calib, 8),
                        bright_inside=(
                            int(any((c == h) & locs & (v[:, 0] == get_max[j])))
                            if tot_nuc[j]
                            else 1
                        ),
                    )
                )
            fields.append(
                dict(
                    dataset=d,
                    field=fld,
                    nuclei=len(nlabels),
                    cell_masks=int(np.sum(ca[1:] > 0)),
                    reciprocal=field_paired,
                )
            )
        eq = np.array_equal(np.sort(cnt), np.sort(reference))
        # Check that published nonzero nascent intensities come from the localized spots.
        g = np.sort(np.array(global_nuc))
        ref = published[published > 0]
        ids = np.searchsorted(g, ref)
        near = np.minimum(
            abs(g[np.maximum(ids - 1, 0)] - ref), abs(g[np.minimum(ids, len(g) - 1)] - ref)
        )
        hit = int(np.sum(near < 1e-5))
        assert eq, "Whole-cell marginal did not reproduce"
        assert hit / len(ref) > 0.99

        checks.append(
            dict(
                dataset=d,
                calibration=calib,
                G1_masks=total,
                published_counts=len(reference),
                derived_counts=len(cnt),
                equal_nonempty_histogram=eq,
                reported_nonzero_peaks=len(ref),
                peak_matches=hit,
                reported_G1=len(published),
                positive_nuclear=len(global_nuc),
            )
        )
        print(checks[-1], flush=True)
    assert len(fields) == 135 and len(cells) == 4746
    put("gal10_pairs.csv", cells)
    put("gal10_fields.csv", fields)
    put("audit.csv", checks)


if __name__ == "__main__":
    b, g = get_data()
    mouse(b)
    yeast(g)
