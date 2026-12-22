"""
KS19 photoionization-model gallery for all components of the final catalogue (Metal_properties_N_line.csv).

Output (OUT, on the SSD), PNG for a static web page (GitHub Pages):
  corner/<qso>_sys<S>_comp<C>_corner.png      corner plot of the KS19 posterior (KS19_posteriors_abund/abund_*.dat;
                                              sampled parameters n, [alpha/H], [C/H], [N/H], N_HI with independent
                                              flat priors on the abundances; [C/alpha], [N/alpha] derived)
  ionization_models/<qso>_sys<S>_comp<C>_model.png
        top: observed columns (detections with 1 sigma; upper limits as arrows) and the KS19 model (median, 16-84%
             over 300 posterior draws); bottom: residual log N_obs - log N_model
             (detections: error = obs and model errors in quadrature; limits: arrow from limit - model median)
  velocity_plots/<qso>_sys<S>_vplot.png        normalised COS spectrum used for the VPFIT fits (+ O VI doublet always, and
        optical UVES/HIRES MgII/FeII panels with good S/N from Resource/optical_spec/lowion_N; added 2026-12-07)
        display-only ions C III, Si III, Si II, N II-IV, O II-IV wherever covered (2026-12-07); HST NUV (COS/STIS)
        data-only panels for lines outside COS FUV, empirical S/N >= 3 (Resource/nuv_specs; 2026-12-18)
        (ind_abs/line_catalog/metal_fit/fields/<qso>/fit_spec/*norm*) around
        every H I Lyman line (up to 6) and every metal ion used in the KS19 inputs of the system (commented lines
        excluded): all major transitions of each ion (doublets complete) plus the transition named for a limit
        (e.g. NIII_763); display-only extra ions in EXTRA_PANELS (PKS0552 sys 3: C II).
        Transitions redward of COS use the NUV/STIS spectrum (fit_spec/civ_nuv/*normed.dat, STIS LSF lsf_stis_n1.dat).
        Profiles: comp_final_sys*_<qso>.dat (H I only from metalfit_read.dat for metal-free systems), plus detected
        input ions missing there (metalfit_read.dat within 150 km/s; PG1522 sys 26 C IV from the STIS VPFIT fit).
        Dashed coloured: individual components, drawn only in panels of their own ion; red: total model of all
        ions (blends included). Line data: VPFIT 12.4 atom.dat + missing lines from vpfit12/atom.dat (+ N III 763).
        Vertical dashed lines: KS19-modelled components (labels = comp numbers). Interloping absorption is not modelled.
  galaxy_images/<qso>_sys<S>_hst.png, _muse.png  HST cutout of the smallest-D/Rvir host(s) and MUSE white-light image
        with the host and its group members (see the "galaxy" stage)
  final_results/ (summary figures, added on request; manifest final_results/results.json -> top of index.html)
  index.html, README.md, catalogue.csv
Ionization-model grids: the same KS19 Cloudy grids and interpolation in z (0-1) as pie.py.
Usage: python make_gallery.py [corner] [model] [vplot] [galaxy] [index]   (no argument: all)
"""
import os, sys, warnings, re
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

KS = "/Users/dsayak/Work/PC/Metallicity_Project/catalog_refined/Modeling_KS19/"
DATA = "/Users/dsayak/Work/PC/Metallicity_Project/catalog_refined/"
CATD = "/Users/dsayak/Work/PC/Metallicity_Project/catalog/"
OUT = "/Volumes/PortableSSD/PC/MUSEQuBES/KS19_model_gallery/"
sys.path.insert(0, KS); sys.path.insert(0, KS + "diagnostics")
import vptools as V                                                                     # noqa: E402

# atomic data: vptools reads the VPFIT 12.4 atom.dat, which lacks e.g. N IV 765, C II 903; add every missing
# line of the fuller vpfit12 atom.dat (+ N III 763 by hand) for the plots only (vptools fits are unchanged)
_ATOM2 = "/Users/dsayak/Work/PC/vpfit_install/vpfit12/atom.dat"
for _l in open(_ATOM2):
    _m = re.match(r"^(\S+(?: [IVX]+)?)\s+([\d.]+)\s+([\d.Ee+-]+)\s+([\d.Ee+-]+)", _l)
    if _m and _m.group(1)[0].isupper() and not _l.startswith(("!", " ", "<", ">", "__", "??")):
        try:
            _ion, _t = _m.group(1).replace(" ", ""), tuple(float(x) for x in _m.groups()[1:])
        except ValueError:
            continue
        _L = V.ATOMS.setdefault(_ion, [])
        if all(abs(_t[0] - x[0]) > 0.05 for x in _L):
            _L.append(_t)
for _ion, _t in [("NIII", (763.334, 0.0820, 3.0e9))]:
    if all(abs(_t[0] - x[0]) > 0.05 for x in V.ATOMS.setdefault(_ion, [])):
        V.ATOMS[_ion].append(_t)


def named_line(nm):
    """input-file name -> (ion, rest wavelength or None). 'CII_903a' -> stronger of the 903 doublet, 'b' -> 2nd."""
    ion, _, t = nm.partition("_")
    if not t or ion not in V.ATOMS:
        return ion, None
    mm = re.match(r"(\d+)([a-z]?)", t)
    w0 = int(mm.group(1))                                      # names carry the truncated wavelength
    c = sorted([x for x in V.ATOMS[ion] if w0 <= x[0] < w0 + 1], key=lambda x: -x[1]) or \
        sorted([x for x in V.ATOMS[ion] if abs(x[0] - w0) < 1.5], key=lambda x: abs(x[0] - w0))
    if not c:
        return ion, None
    k = "ab".index(mm.group(2)) if mm.group(2) in "ab" and mm.group(2) else 0
    return ion, c[min(k, len(c) - 1)][0]


DO = set(sys.argv[1:]) or {"corner", "model", "vplot", "galaxy", "index"}
for d in ["corner", "ionization_models", "velocity_plots"]:
    os.makedirs(OUT + d, exist_ok=True)
cat = pd.read_csv(KS + "Metal_properties_N_line.csv", index_col=0).sort_values(["sl", "sys", "comp"]).reset_index(drop=True)
post = lambda r: np.loadtxt(KS + f"KS19_posteriors/corner2_sys{r.sys}_comp{r.comp}_{r.sl}.dat.dat")
FLAG = {0: "upper limit", 1: "detection", 2: "lower limit", 6: "unconstrained"}
ALPHA = ("O", "Si", "S", "Mg", "Ne")


ABUND = lambda r: np.loadtxt(KS + f"KS19_posteriors_abund/abund_sys{r.sys}_comp{r.comp}_{r.sl}.dat")   # n,a/H,C/H,N/H,NHI,C/a,N/a
COLS = {"Z": 1, "CH": 2, "NH": 3, "CAL": 5, "NAL": 6}


def qstr(r, key, P=None, html=False):
    """value string for a flagged quantity: detection = median (+84th/-16th); upper limit (flag 0) = 95th percentile;
    lower limit (flag 2) = 5th percentile; unconstrained (flag 6) = no value (2026-12-06: limits were medians before)"""
    P = ABUND(r) if P is None else P
    x = P[:, COLS[key]]; fl = int(getattr(r, key + "_flag"))
    if fl == 0:
        return f"< {np.percentile(x, 95):+.2f}"
    if fl == 2:
        return f"> {np.percentile(x, 5):+.2f}"
    if fl == 6:
        return "unconstrained"
    lo, md, hi = np.percentile(x, [16, 50, 84])
    return f"{md:+.2f} <sup>+{hi - md:.2f}</sup><sub>−{md - lo:.2f}</sub>" if html else f"{md:+.2f} (+{hi - md:.2f}/−{md - lo:.2f})"


def tag(r):
    return f"{r.sl}_sys{r.sys}_comp{r.comp}"


def inp_lines(r):
    L = []
    if not os.path.exists(DATA + f"sys{r.sys}_comp{r.comp}_{r.sl}.dat"):    # input file absent (Q0107 sys52 comp2)
        return L
    for l in open(DATA + f"sys{r.sys}_comp{r.comp}_{r.sl}.dat"):
        p = l.split()
        if len(p) >= 3 and not l.lstrip().startswith("#"):
            L.append((p[0], float(p[1]), float(p[2])))
    return L


# ---------------------------------------------------------------------------------------------- corner plots
if "corner" in DO:
    import corner
    for r in cat.itertuples():
        p = np.loadtxt(KS + f"KS19_posteriors_abund/abund_sys{r.sys}_comp{r.comp}_{r.sl}.dat")[:, :5]   # n, a/H, C/H, N/H, NHI
        fig = corner.corner(p, labels=[r"log $n_{\rm H}$", r"[$\alpha$/H]", r"[C/H]", r"[N/H]", r"log $N_{\rm HI}$"],
                            quantiles=[0.16, 0.5, 0.84], show_titles=True, title_fmt=".2f", smooth=1, smooth1d=1,
                            title_kwargs={"fontsize": 9}, label_kwargs={"fontsize": 10})
        _ax = np.array(fig.axes).reshape(5, 5)                     # diagonal titles: limits as 95th / 5th percentile
        for _k, (_key, _lab) in enumerate([("Z", r"[$\alpha$/H]"), ("CH", "[C/H]"), ("NH", "[N/H]")], start=1):
            if getattr(r, _key + "_flag") in (0, 2, 6):
                _ax[_k, _k].set_title(f"{_lab} {qstr(r, _key)}", fontsize=9)
        fig.suptitle(f"{r.sl}  sys {r.sys}  comp {r.comp}   z = {r.zHI:.5f}   log N(HI) = {r.NHI:.2f}\n"
                     f"[α/H] {qstr(r, 'Z')},  [C/H] {qstr(r, 'CH')},  [N/H] {qstr(r, 'NH')}\n"
                     f"derived: [C/α] {qstr(r, 'CAL')},  [N/α] {qstr(r, 'NAL')}   (limits: 95th / 5th percentile)", fontsize=10, y=1.06)
        fig.savefig(OUT + f"corner/{tag(r)}_corner.png", dpi=80, bbox_inches="tight"); plt.close(fig)
    print("corner plots:", len(cat))

# ---------------------------------------------------------------------------------------------- ionization models
if "model" in DO:
    from scipy.interpolate import interp1d
    src = open(KS + "pie.py").read()
    exec(src[:src.index("# sys_id_this = 27")])                                     # pie_model, read_grid, elem_dictt ...
    zs, zf, el_ = ["00", "02", "04", "06", "08", "10"], ["0", "2", "4", "6", "8", "10"], [149938, 149935, 150169, 151217, 152767, 154407]
    allz = []
    for a, b, e in zip(zs, zf, el_):
        elem_all, ion_states = read_grid(f"/Users/dsayak/Work/CloudyGrid_KS19/z{a}/", f"grid_piez{b}.ionfrac", e)
        allz.append(ion_states)
    fz = interp1d(np.round(np.arange(0, 1.1, 0.2), 1), allz, axis=0)
    PRED = [("CIV*", "Carbon", 4), ("OVI*", "Oxygen", 6), ("SiIV*", "Silicon", 4), ("OIII*", "Oxygen", 3)]
    rng = np.random.default_rng(5)
    for r in cat.itertuples():
        if not os.path.exists(DATA + f"sys{r.sys}_comp{r.comp}_{r.sl}.dat"):    # input file absent (Q0107 sys52 comp2)
            print("model: no input file, kept old plot:", r.sl, r.sys, r.comp); continue
        pm = pie_model(DATA + f"sys{r.sys}_comp{r.comp}_{r.sl}.dat", fz(min(max(r.zHI, 0), 1)), elem_all)
        ions, el, ist, Nv, Ne = list(pm.ions), list(pm.el_names), list(pm.Istates), np.atleast_1d(pm.Nvals), np.atleast_1d(pm.Nerrs)
        pred = []                                                                   # no predicted ions shown
        names = ions + [p[0] for p in pred]; allel = el + [p[1] for p in pred]; allis = ist + [p[2] for p in pred]
        p = post(r); sub = p[rng.choice(len(p), 300, replace=False)]
        M = np.array([[np.log10(pm.Ni(e, i, s[0], s[1], s[4], s[2], s[3])[0]) for e, i in zip(allel, allis)] for s in sub])
        lo, md, hi = np.percentile(M, [16, 50, 84], axis=0); x = np.arange(len(names))
        fig, (ax, axr) = plt.subplots(2, 1, figsize=(max(6, .62 * len(names) + 1.5), 5.2), sharex=True,
                                      gridspec_kw=dict(height_ratios=[2.3, 1], hspace=.05))
        ax.fill_between(x, lo, hi, color="C3", alpha=.25, lw=0); ax.plot(x, md, "C3-", lw=1.3, label="KS19 model (16–84%)")
        n = len(ions); low = np.isclose(Ne[:n], 1.0); det = (Ne[:n] > 0) & ~low; upl = Ne[:n] < 0
        ax.errorbar(x[:n][det], Nv[:n][det], yerr=Ne[:n][det], fmt="o", color="k", ms=6, zorder=4, label="observed")
        ax.errorbar(x[:n][upl], Nv[:n][upl], yerr=.25, uplims=True, fmt="v", color="k", mfc="w", ms=6, zorder=4, label="upper limit")
        if low.any():
            ax.errorbar(x[:n][low], Nv[:n][low], yerr=.25, lolims=True, fmt="^", color="k", mfc="w", ms=6, zorder=4, label="lower limit")
        ax.set_ylabel(r"log $N$ [cm$^{-2}$]"); ax.legend(fontsize=7, loc="upper right", ncol=3, frameon=False)
        ax.set_title(f"{r.sl}  sys {r.sys}  comp {r.comp}   z = {r.zHI:.5f}:  log n = {r.n:.2f},  [α/H] {qstr(r, 'Z')},  "
                     f"[C/H] {qstr(r, 'CH')},  [N/H] {qstr(r, 'NH')}", fontsize=8)
        sig = np.hypot(np.where(det, Ne[:n], 0), (hi[:n] - lo[:n]) / 2)
        res = Nv[:n] - md[:n]; R = 1.0                                              # residual panel cropped to +-1 dex
        rc = np.clip(res, -0.93 * R, 0.93 * R); out = np.abs(res) > 0.93 * R
        axr.axhline(0, color="C3", lw=1); axr.axhspan(-.2, .2, color="0.9", zorder=0)
        d_in = det & ~out
        axr.errorbar(x[:n][d_in], res[d_in], yerr=sig[d_in], fmt="o", color="k", ms=5)
        axr.errorbar(x[:n][upl & ~out], res[upl & ~out], yerr=.2, uplims=True, fmt="v", color="k", mfc="w", ms=5)
        axr.errorbar(x[:n][low & ~out], res[low & ~out], yerr=.2, lolims=True, fmt="^", color="k", mfc="w", ms=5)
        for i_ in np.nonzero(out)[0]:                                               # off-scale: hollow triangle at the edge
            axr.plot(x[i_], rc[i_], "^" if res[i_] > 0 else "v", ms=8, mfc="none", mec="0.35", mew=1.2)
        for i_ in np.nonzero((upl & (res < 0)) | (low & (res > 0)))[0]:            # model violates the limit
            axr.plot(x[i_], rc[i_], "v" if upl[i_] else "^", ms=9, mfc="none", mec="C3", mew=1.5)
        axr.set_ylabel(r"obs $-$ model" + "\n[dex]", fontsize=9); axr.set_ylim(-R, R)
        axr.set_xticks(x, names, rotation=0, fontsize=8); axr.set_xlim(-.5, len(names) - .5)
        fig.savefig(OUT + f"ionization_models/{tag(r)}_model.png", dpi=100, bbox_inches="tight"); plt.close(fig)
    print("model plots:", len(cat))

# ---------------------------------------------------------------------------------------------- velocity plots
if "vplot" in DO:
    def comp_list(q, s, zs_):
        f = CATD + f"comp_final_sys{s}_{q}.dat"
        out = []
        if os.path.exists(f):
            for l in open(f):
                p = l.replace("H I ", "HI ").split()
                if len(p) >= 7 and p[0] in V.ATOMS:
                    try:
                        out.append((p[0], float(p[1]), float(p[3]), float(p[5])))
                    except ValueError:
                        pass
            return out, "comp_final"
        zc = np.mean(zs_)
        mf = [c for c in V.metalfit_comps(q) if abs(c[1] - zc) / (1 + zc) * V.C < 400]
        return mf, "metalfit_read (no comp_final)"

    # profiles of ions detected in the KS19 inputs but absent from comp_final: metalfit_read within 150 km/s, or
    # dedicated fits (PG1522 sys 26 C IV: STIS VPFIT, diagnostics/run_pg1522_z0729_metals/CIV_stis/*.f26)
    EXTRA_PANELS = {("PKS0552-640", 3): ["CII"],
                    ("Q0107-0235", 52): ["NIII", "CII", "SiII", "SiIII", "SiIV"]}   # sys52 comp2 input file absent: ions of the earlier plot
    # display-only ions shown whenever covered, modelled or not (user, 2026-12-07); major() picks the transitions
    # (N II 1084/916, N III 990/764/685, O IV 788/608/554, O III 833/702, O II 832-834, Si II 1260/1193/1190)
    DISPLAY_IONS = ["CIII", "SiIII", "SiII", "NII", "NIII", "NIV", "OIV", "OIII", "OII"]
    MANUAL = {("PG1522+101", 26): [("CIV", 0.7287382993, 13.74593, 12.947146)]}

    # ions refitted after comp_final was written: profiles within 300 km/s taken from metalfit_read.dat instead
    REFIT = {("HE0439-5254", 18): ["NIII", "SV"]}                # 2026-12-21 (user): NIII and SV of comp 4 added

    def add_missing(q, s, g, comps):
        rf = REFIT.get((q, s), [])
        if rf:
            zq = g.zHI.values[np.argmax(g.NHI.values)]
            comps = [c for c in comps if c[0] not in rf] + [c for c in V.metalfit_comps(q) if c[0] in rf
                                                            and abs(c[1] - zq) / (1 + zq) * V.C < 300]
        have = {c[0] for c in comps}; add = list(MANUAL.get((q, s), []))
        mf = None
        for r in g.itertuples():
            for nm, N, e in inp_lines(r):
                ion, _ = named_line(nm)
                if ion == "HI" or e <= 0 or ion in have or any(a[0] == ion for a in add):
                    continue
                mf = V.metalfit_comps(q) if mf is None else mf
                add += [c for c in mf if c[0] == ion and abs(c[1] - r.zHI) / (1 + r.zHI) * V.C < 150]
        return comps + [a for a in add if a[0] not in have]

    # optical (UVES/HIRES) MgII doublet + FeII multiplet panels (2026-12-07): normalised spectra and continua of
    # Resource/optical_spec/lowion_N (specio.load, vac-helio), models from optical_comps/<sl>_sys<S>.dat
    # (export_optical_comps.py: MCMC best fit, or the hand VPFIT fit in vpfit_custom/ where present), Gaussian LSF
    # FWHM = c/R. A transition is shown only with good S/N: >= 80% of +-300 km/s covered, median S/N/pix >= 3.
    OPTD = "/Users/dsayak/Work/PC/MUSEQuBES/Resource/optical_spec/lowion_N/"
    sys.path.insert(0, OPTD)
    OPT_LINES = [("MgII", 2796.354), ("MgII", 2803.531), ("FeII", 2344.214), ("FeII", 2374.461), ("FeII", 2382.765),
                 ("FeII", 2586.650), ("FeII", 2600.173)]
    OPT_SNMIN = 3.0
    _optc = {}

    def opt_segments(q):
        if q not in _optc:
            try:
                import specio
                _optc[q] = [d for d in specio.load(q) if d.get("norm", True)]
            except Exception:
                _optc[q] = []
        return _optc[q]

    def opt_comps(q, s):
        f = OPTD + f"optical_comps/{q}_sys{s}.dat"
        if not os.path.exists(f):
            return [], ""
        hdr = open(f).readline().strip("# \n")
        return [(p[0], float(p[1]), float(p[2]), float(p[3]), p[4]) for p in
                (l.split() for l in open(f) if not l.startswith("#"))], hdr

    def opt_panels(q, z0):
        out = []
        for ion, lam in OPT_LINES:
            lc = lam * (1 + z0); best = None
            for d in opt_segments(q):
                v = V.C * (d["w"] / lc - 1); m = np.abs(v) < 300
                if m.sum() < 0.8 * 600 / (V.C * np.median(np.diff(d["w"])) / lc):
                    continue
                sn = np.median(1 / d["e"][m])
                if sn >= OPT_SNMIN and (best is None or sn > best[0]):
                    best = (sn, d)
            if best:
                out.append((ion, lam, best[1]))
        return out

    def opt_model(w, R, comps, ion, lam):
        """normalised Voigt model at observed wavelengths w for the components of `ion`, Gaussian LSF c/R"""
        from fit_lowion import tau_line, ATOM                       # same Morton (2003) data as the optical fits
        at = [x for x in ATOM[ion][0] if abs(x[0] - lam) < 0.05][0]
        lm = np.median(w); dvf = 0.25
        wf = lm * np.exp(np.arange(np.log(w.min() / lm), np.log(w.max() / lm), dvf / V.C))
        tau = np.zeros_like(wf)
        for c_ in comps:
            if c_[0] == ion:
                tau += tau_line(V.C * (wf / (lam * (1 + c_[1])) - 1), at[0], at[1], at[2], c_[3], c_[2])
        sig = V.C / R / 2.3548 / dvf; k = np.exp(-0.5 * (np.arange(-int(5 * sig), int(5 * sig) + 1) / sig) ** 2)
        fl = np.convolve(np.pad(np.exp(-tau), len(k) // 2, mode="edge"), k / k.sum(), mode="valid")
        return np.interp(w, wf, fl[:len(wf)])

    # medium-resolution HST NUV spectra (2026-12-18, display only: no N measurement, no model): COS G185M/G225M/G285M,
    # STIS E230M/G230M, archive HASP coadds only (not spec_*_nuv.dat / norm_*_STIS.dat; Resource/nuv_specs, mast_search/README.md;
    # all vac-helio, flux units). Shown for the transitions below when not covered by COS FUV and not already a panel
    # (STIS civ_nuv panels with models are kept), >= 80% of +-300 km/s covered and median S/N >= 3 per resolution element measured from
    # the scatter of the binned flux (not the ERROR column); best dataset by that S/N. Continuum: local Legendre (order 2) over +-1500 km/s, catalogue components masked
    # (+-120 km/s), iterative clipping (-2/+3 sigma). The norm_*_STIS.dat E230M files are NOT used (S/N ~5x too low).
    NUVD = "/Users/dsayak/Work/PC/MUSEQuBES/Resource/nuv_specs/"
    _Q14 = NUVD + "Q1435-0134_STIS/MAST_2026-02-05T0749/MAST_2026-02-05T0749/HST/"
    NUV_DS = {"PG1522+101": [("G185M", NUVD + "PG1522+101_NUV/hst_13846_cos_pg1522p101_g185m_lco7_cspec.fits"),
                             ("E230M", NUVD + "PG1522+101_NUV/hst_13846_stis_pg1522p101_e230m_oco7_cspec.fits")],
              "Q1435-0134": [("G185M", _Q14 + "hst_13846_cos_lbqs1435-0134_g185m_lco7_cspec.fits"),
                             ("E230M", _Q14 + "hst_13846_stis_lbqs1435-0134_e230m_oco7_cspec.fits")],
              "PKS0232-04": [("G185M+G225M", NUVD + "PKS0232-04_NUV/hst_13846_cos_phl1377_g185m-g225m_lco7_cspec.fits"),
                             ("E230M", NUVD + "PKS0232-04_NUV/hst_8673_stis_pks0232-04_e230m_o642_cspec.fits")],
              "PKS0405-12": [("G230M", NUVD + "PKS0405-12_NUV/hst_7290_stis_pks0405-12_g230m_o583_cspec.fits")],
              "HE0439-5254": [("G285M", NUVD + "HE0439-5254_NUV/hst_11520_cos_he0439-5254_g285m_lb4r_cspec.fits")]}
    NUV_RES = {"E230M": 10., "G185M": 15., "G185M+G225M": 15., "G285M": 15., "G230M": 30.}   # resolution element [km/s]
    NUV_LINES = [("NV", 1238.821), ("NV", 1242.804), ("CII", 1334.532), ("SiIV", 1393.755), ("SiIV", 1402.770),
                 ("SiII", 1526.707), ("CIV", 1548.204), ("CIV", 1550.781), ("FeII", 1608.451), ("AlII", 1670.789),
                 ("SiII", 1808.013), ("AlIII", 1854.716), ("AlIII", 1862.790)]
    _nuvc = {}

    def nuv_data(q):
        if q not in _nuvc:
            out = []
            for grat, f in NUV_DS.get(q, []):                    # HASP coadds only (user, 2026-12-18)
                from astropy.io import fits
                dd = fits.getdata(f, 1); w, fl, er = dd["WAVELENGTH"][0], dd["FLUX"][0], dd["ERROR"][0]
                ok = np.isfinite(fl) & np.isfinite(er) & (er > 0) & (fl != 0)
                out.append(dict(name=grat, res=NUV_RES[grat], w=np.asarray(w[ok], float), f=np.asarray(fl[ok], float), e=np.asarray(er[ok], float)))
            _nuvc[q] = out
        return _nuvc[q]

    def nuv_norm(d, lc, vcomp):
        """local continuum around lc; returns v, f/c, e/c (+-1500 km/s) and the empirical S/N per resolution element.
        Noise: robust bin-to-bin differences (MAD/sqrt2) of the flux binned to one resolution element, outside the
        masked components (median continuum / scatter); the HASP ERROR arrays are not used for the S/N."""
        v = V.C * (d["w"] / lc - 1); m = np.abs(v) < 1500
        if m.sum() < 50:
            return None
        v, f_, e_ = v[m], d["f"][m], d["e"][m]
        use = np.ones(len(v), bool)
        for vc in vcomp:
            use &= np.abs(v - vc) > 120
        if use.sum() < 30:
            return None
        nb = max(1, int(round(d["res"] / np.median(np.diff(v)))))                  # pixels per resolution element
        k_ = len(v) // nb * nb
        fb = f_[:k_].reshape(-1, nb).mean(1); ub = use[:k_].reshape(-1, nb).all(1)
        dd = np.diff(fb)[ub[1:] & ub[:-1]]
        if len(dd) < 10:
            return None
        sig = 1.4826 * np.median(np.abs(dd - np.median(dd))) / np.sqrt(2)          # flux units, per resolution element
        sigp = sig * np.sqrt(nb)                                                    # approx. per pixel (clipping)
        for _ in range(8):
            cf = np.polynomial.legendre.legfit(v[use] / 1500, f_[use], 2)
            c = np.polynomial.legendre.legval(v / 1500, cf); r = (f_ - c) / sigp
            nu = use & (r > -2.5) & (r < 3)
            if nu.sum() < 30 or (nu == use).all():
                break
            use = nu
        if np.median(c) <= 0 or sig <= 0:
            return None
        return v, f_ / c, e_ / c, float(np.median(c[np.abs(v) < 300]) / sig) if (np.abs(v) < 300).any() else 0.

    def nuv_panels(q, z0, g, have):
        vcomp = [V.C * (zz - z0) / (1 + z0) for zz in g.zHI.values]
        out = []
        for ion, lam in NUV_LINES:
            if (ion, round(lam)) in have:
                continue
            lc = lam * (1 + z0); best = None
            for d in nuv_data(q):
                v = V.C * (d["w"] / lc - 1); m = np.abs(v) < 300
                if m.sum() < 5:
                    continue
                dvp = np.median(np.diff(v[m]))
                if m.sum() < 0.8 * 600 / dvp:
                    continue
                nn = nuv_norm(d, lc, vcomp)
                if nn is None:
                    continue
                mm = np.abs(nn[0]) < 300; sn = nn[3]; sn_err = np.median(1 / nn[2][mm])   # cut/rank on S/N per resel
                if sn >= 3 and (best is None or sn > best[0]):
                    best = (sn, dict(name="NUV " + d["name"], v=nn[0], f=nn[1], e=nn[2], sn=sn, sn_err=sn_err, nuv=True))
            if best:
                out.append((ion, lam, best[1]))
        return out

    CCOL = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22"]
    for (q, s), g in cat.groupby(["sl", "sys"]):
        fs = [x for x in os.listdir(V.FIELDS + f"{q}/fit_spec") if "norm" in x.lower()][0]      # spectrum used for the fits
        wv, fn, en = np.loadtxt(V.FIELDS + f"{q}/fit_spec/{fs}", unpack=True, usecols=(0, 1, 2))
        ok = np.isfinite(fn) & np.isfinite(en); wv, fn, en = wv[ok], fn[ok], en[ok]
        # NUV (STIS) spectrum used for transitions redward of COS (civ_nuv/*normed.dat; STIS pixel LSF lsf_stis_n1)
        nuvd = V.FIELDS + f"{q}/fit_spec/civ_nuv/"
        nf = [x for x in os.listdir(nuvd) if x.endswith("normed.dat")] if os.path.isdir(nuvd) else []
        if nf:
            wx, fx, ex = np.loadtxt(nuvd + nf[0], unpack=True, usecols=(0, 1, 2))
            ok = np.isfinite(fx) & np.isfinite(ex); wx, fx, ex = wx[ok], fx[ok], ex[ok]
            kst = np.loadtxt(nuvd + "lsf_stis_n1.dat")[:, 1]; kst = kst / kst.sum()
        else:
            wx = np.array([])
        z0 = g.zHI.values[np.argmax(g.NHI.values)]
        comps, csrc = comp_list(q, s, g.zHI.values)
        comps = add_missing(q, s, g, comps)
        if not any(c[0] == "OVI" for c in comps):           # O VI profile (display): metalfit_read within 400 km/s
            comps += [c for c in V.metalfit_comps(q) if c[0] == "OVI" and abs(c[1] - z0) / (1 + z0) * V.C < 400]
        _have = {c[0] for c in comps}; _mf = V.metalfit_comps(q)     # display ions: metalfit_read profiles within 150 km/s
        comps += [c for c in _mf if c[0] in DISPLAY_IONS and c[0] not in _have
                  and min(abs(c[1] - zz) / (1 + zz) * V.C for zz in g.zHI.values) < 150]
        # panels: H I Lyman series + every metal ion used in the KS19 modelling of the system's components
        # (commented-out input lines excluded): the transition named for a limit (e.g. NIII_763) and, for fitted
        # ions (no suffix), all major transitions (f*lam >= 0.15 of the strongest, max 4)
        want = {}

        def major(ion):                                   # f*lam >= 0.15 of the strongest, max 5 (doublets kept)
            tl = V.ATOMS[ion]; top = max(f * l for l, f, _ in tl)
            nmax = {"OI": 2}.get(ion, 5)                 # O I: only the two strongest (1302, 989)
            return [t[0] for t in sorted([t for t in tl if t[1] * t[0] >= 0.15 * top], key=lambda t: -t[1] * t[0])[:nmax]]

        for r in g.itertuples():
            for nm, N, e in inp_lines(r):
                ion, lam = named_line(nm)
                if ion == "HI" or ion not in V.ATOMS:
                    continue
                want.setdefault(ion, set()).update(round(x, 3) for x in major(ion) + ([lam] if lam else []))
        for ion in EXTRA_PANELS.get((q, s), []) + ["OVI"] + DISPLAY_IONS:   # display-only ions (not in the KS19 inputs); O VI always
            want.setdefault(ion, set()).update(round(x, 3) for x in major(ion))

        def covered(lam, w=None):
            if w is None:
                return covered(lam, wv) or covered(lam, wx)
            return np.sum(np.abs(w / (lam * (1 + z0)) - 1) * V.C < 300) > 50      # real data in the window (gaps)

        def nuv_model(w, cc):
            return np.convolve(np.pad(V.model(w, cc, conv=False), len(kst) // 2, mode="edge"), kst[::-1], mode="valid")[:len(w)]

        groups = []
        for ion, ls in want.items():
            sel = sorted(l for l in ls if covered(l))
            if sel:
                groups.append((min(sel), [(ion, l) for l in sel]))
        hi_tr = [("HI", l[0]) for l in V.lyman(6) if covered(l[0])]
        tr = hi_tr + [t for _, grp in sorted(groups, key=lambda g_: g_[0]) for t in grp]
        ocomps, osrc = opt_comps(q, s)
        opt = opt_panels(q, z0)
        print(f"  {q} sys{s}: optical panels", [f"{i_}{l_:.0f}({d_['name']})" for i_, l_, d_ in opt] or "none")
        tr = tr + [(ion, lam, d) for ion, lam, d in opt]
        nuv = [t_ for t_ in nuv_panels(q, z0, g, {(t_[0], round(t_[1])) for t_ in tr if len(t_) == 2})
               if not covered(t_[1], wv)]                                      # not in COS FUV, not already a panel
        if nuv:
            print(f"  {q} sys{s}: NUV panels", [f"{i_}{l_:.0f}({d_['name']}, S/N {d_['sn']:.1f} [ERR {d_['sn_err']:.0f}])" for i_, l_, d_ in nuv])
        tr = tr + nuv
        ncol = 1 if len(tr) <= 9 else (2 if len(tr) <= 26 else 3); nrow = int(np.ceil(len(tr) / ncol))
        fig, axs = plt.subplots(nrow, ncol, figsize=(6.2 * ncol, 1.15 * nrow + .9), sharex=True, squeeze=False)
        axs_flat = axs.T.ravel()
        vr = 400
        for ax, item in zip(axs_flat, tr):
            ion, lam = item[:2]
            if len(item) == 3 and item[2].get("nuv"):                   # HST NUV panel: data only
                d = item[2]; m = np.abs(d["v"]) < vr
                ax.step(d["v"][m], d["f"][m], where="mid", color="k", lw=.55); ax.step(d["v"][m], d["e"][m], where="mid", color="0.65", lw=.4)
                for r in g.itertuples():
                    ax.axvline(V.C * (r.zHI - z0) / (1 + z0), color="C0", ls="--", lw=.6)
                ax.axhline(1, color="0.75", lw=.4); ax.axhline(0, color="0.75", lw=.4)
                ax.set_ylim(-.1, 1.45); ax.set_xlim(-vr, vr)
                ax.text(.01, .08, f"{ion} {lam:.0f}  ({d['name']}, S/N/resel≈{d['sn']:.0f}, no model)", transform=ax.transAxes, fontsize=8,
                        bbox=dict(fc="w", ec="none", alpha=.7, pad=.5))
                continue
            if len(item) == 3:                                          # optical panel
                d = item[2]; lc = lam * (1 + z0); m = np.abs(d["w"] / lc - 1) * V.C < vr
                W = d["w"][m]; v = V.C * (W / lc - 1); Ra = np.atleast_1d(d["R"]); R = float(np.median(Ra[m]) if len(Ra) == len(d["w"]) else Ra[0])
                ax.step(v, d["f"][m], where="mid", color="k", lw=.55); ax.step(v, d["e"][m], where="mid", color="0.65", lw=.4)
                if any(c_[0] == ion for c_ in ocomps):
                    for ic, cc in enumerate([c_ for c_ in ocomps if c_[0] == ion]):
                        mc = opt_model(W, R, [cc], ion, lam)
                        if mc.min() < 0.98:
                            ax.plot(v, mc, color=CCOL[ic % len(CCOL)], lw=.7, ls="--", alpha=.9)
                    ax.plot(v, opt_model(W, R, ocomps, ion, lam), "C3", lw=1.1)
                for r in g.itertuples():
                    ax.axvline(V.C * (r.zHI - z0) / (1 + z0), color="C0", ls="--", lw=.6)
                ax.axhline(1, color="0.75", lw=.4); ax.axhline(0, color="0.75", lw=.4)
                ax.set_ylim(-.1, 1.45); ax.set_xlim(-vr, vr)
                ax.text(.01, .08, f"{ion} {lam:.0f}  ({d['name'].replace('SQUAD', 'UVES').replace('coadd', 'HIRES' if q == 'PG1522+101' else 'UVES')})",
                        transform=ax.transAxes, fontsize=8, bbox=dict(fc="w", ec="none", alpha=.7, pad=.5))
                continue
            cos = covered(lam, wv)
            W, Fn, En, mod = (wv, fn, en, V.model) if cos else (wx, fx, ex, nuv_model)
            lc = lam * (1 + z0); m = (W > lc * (1 - vr / V.C) - 1) & (W < lc * (1 + vr / V.C) + 1)
            v = V.C * (W[m] / lc - 1)
            ax.step(v, Fn[m], where="mid", color="k", lw=.55); ax.step(v, En[m], where="mid", color="0.65", lw=.4)
            try:                                                                    # individual components, then total
                for ic, cc in enumerate(comps):
                    if cc[0] != ion:                                                # other ions: in the total only
                        continue
                    mc = mod(W[m], [cc])
                    if mc.min() < 0.98:
                        ax.plot(v, mc, color=CCOL[ic % len(CCOL)], lw=.7, ls="--", alpha=.9)
                ax.plot(v, mod(W[m], comps), "C3", lw=1.1)
            except Exception as ex:
                print(f"  model failed {q} sys{s} {ion} {lam:.0f}: {ex!r}")
            for r in g.itertuples():
                vv = V.C * (r.zHI - z0) / (1 + z0)
                ax.axvline(vv, color="C0", ls="--", lw=.6)
            ax.axhline(1, color="0.75", lw=.4); ax.axhline(0, color="0.75", lw=.4)
            ax.set_ylim(-.1, 1.45); ax.set_xlim(-vr, vr)
            lab = f"{ion} {lam:.0f}" if sum(1 for t_ in tr if t_[0] == ion and round(t_[1]) == round(lam)) == 1 else f"{ion} {lam:.1f}"
            ax.text(.01, .08, lab + ("" if cos else "  (STIS)"), transform=ax.transAxes, fontsize=8, bbox=dict(fc="w", ec="none", alpha=.7, pad=.5))
        for ax in axs_flat[len(tr):]:
            ax.axis("off")
        top = axs[0, 0]
        for r in g.itertuples():
            top.text(V.C * (r.zHI - z0) / (1 + z0), 1.47, f"c{r.comp}", color="C0", fontsize=7, ha="center", va="bottom")
        for ax in axs[-1]:
            ax.set_xlabel(f"v [km/s]  (z = {z0:.5f})")
        fig.suptitle(f"{q}  sys {s}: KS19 components {', '.join('c' + str(c) for c in g.comp)}   "
                     f"(dashed: individual components of the panel ion; red: total Voigt model of all ions; COS LSF, STIS LSF for STIS panels"
                     + ("; UVES/HIRES panels: low-ion optical fit, " + ("hand VPFIT fit" if "VPFIT" in osrc else "MCMC fit") + ", Gaussian LSF" if opt else "") + ("; NUV panels: HST COS/STIS NUV data only, local continuum, no model" if nuv else "") + ")", fontsize=9, y=1.0)
        fig.tight_layout(h_pad=0.05, rect=(0, 0, 1, .985))
        fig.savefig(OUT + f"velocity_plots/{q}_sys{s}_vplot.png", dpi=90, bbox_inches="tight"); plt.close(fig)
    print("velocity plots:", cat.groupby(["sl", "sys"]).ngroups)

# ---------------------------------------------------------------------------------------------- host galaxy images
# galaxy_images/<qso>_sys<S>_hst.png : HST cutout (north up, east left) of the smallest-D/Rvir host of the system
#     (two panels if the components have different hosts); D, log M*, SFR, D/Rvir; arrow towards the QSO; 10 kpc bar
# galaxy_images/<qso>_sys<S>_muse.png: full MUSE white-light image; host circled (yellow), other members of the
#     host's group (group_galaxies2.dat) in cyan squares, QSO marked
if "galaxy" in DO:
    from astropy.io import fits
    from astropy.wcs import WCS
    from astropy.coordinates import SkyCoord
    from astropy.cosmology import FlatLambdaCDM
    import astropy.units as u
    from reproject import reproject_interp
    from matplotlib.patches import Circle, Rectangle
    GS = "/Users/dsayak/Work/PC/MUSEQuBES/Emission_Nebula/environment/group_stud/"
    MH = GS + "metal_coherence/morph_hst/"
    WL = "/Users/dsayak/Work/PC/MUSEQuBES/Resource/Survey_final/white_im_MUSEQuBES/"
    os.makedirs(OUT + "galaxy_images", exist_ok=True)
    cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
    hosts = pd.read_csv(GS + "metal_coherence/minDRvir/clouds_with_host_minDRvir.csv", index_col=0)
    fg = pd.read_csv("/Users/dsayak/Work/PC/MUSEQuBES/Resource/musequbes_fg.csv").set_index("ID")
    mor = pd.read_csv(MH + "morph_galaxies.csv").set_index("gal_id")
    grp = pd.read_csv(GS + "group_galaxies2.dat", sep=r"\s+", comment="#", names=["id", "qso", "zq", "zg", "m", "b", "rvir", "grp"])
    qtab = pd.read_csv("/Users/dsayak/Work/PC/MUSEQuBES/Resource/muse_q_v2.txt", sep=r"\s+", comment="#", usecols=[0, 1, 2],
                       names=["qso", "qra", "qdec"]).set_index("qso")
    GALINFO = {}

    def stretch(im, lo=1, hi=99.7):
        a, b = np.nanpercentile(im, [lo, hi]); x = np.clip((im - a) / (b - a), 0, 1)
        return np.arcsinh(10 * x) / np.arcsinh(10)

    def hst_panel(ax, h, hr, q):
        f = fits.open(MH + f"cutouts/{h}_HST.fits"); sci = f["SCI"].data; w = WCS(f["SCI"].header)
        c0 = SkyCoord(f["SCI"].header["RA"], f["SCI"].header["DEC"], unit="deg")
        re_as = mor.loc[h, "Re_arcsec_med"] if h in mor.index else 0.5
        half = float(np.clip(4 * re_as, 3.0, 12.0)); ps = half / 100                       # 200x200 output, north up
        wn = WCS(naxis=2); wn.wcs.ctype = ["RA---TAN", "DEC--TAN"]; wn.wcs.crval = [c0.ra.deg, c0.dec.deg]
        wn.wcs.crpix = [100.5, 100.5]; wn.wcs.cdelt = [-ps / 3600, ps / 3600]
        im, _ = reproject_interp((sci, w), wn, shape_out=(200, 200))
        ax.imshow(stretch(im, 5, 99.8), origin="lower", cmap="gray_r", extent=[half, -half, -half, half])
        ax.set_xlim(half, -half); ax.set_ylim(-half, half)
        qc = SkyCoord(qtab.loc[q, "qra"], qtab.loc[q, "qdec"], unit="deg")
        dx, dy = [v.to(u.arcsec).value for v in c0.spherical_offsets_to(qc)]                # east, north
        L = 0.75 * half / np.hypot(dx, dy)
        ax.annotate("", xy=(dx * L, dy * L), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="crimson", lw=1.4))
        ax.text(dx * L * 1.08, dy * L * 1.08, "QSO", color="crimson", fontsize=8, ha="center", va="center")
        kpc_as = cosmo.kpc_proper_per_arcmin(hr.zgal).value / 60
        bar = 10 / kpc_as
        ax.plot([-half * 0.9 + bar, -half * 0.9], [-half * 0.85] * 2, color="k", lw=2)
        ax.text(-half * 0.9 + bar / 2, -half * 0.78, "10 kpc", ha="center", fontsize=8)
        sfr = f"< {10 ** hr.logSFR:.2f}" if hr.SFRul else f"{10 ** hr.logSFR:.2f}"
        ax.set_title(f"{h}  (z = {hr.zgal:.4f})", fontsize=9)
        ax.text(0.03, 0.97, f"D = {hr.b_host:.0f} kpc,  D/R$_{{\\rm vir}}$ = {hr.DRvir:.2f}\nlog M$_\\star$ = {hr.logM:.2f}\n"
                f"SFR {sfr} M$_\\odot$ yr$^{{-1}}$\n{'group member' if hr.env == 'group' else 'isolated'}",
                transform=ax.transAxes, va="top", fontsize=8, bbox=dict(fc="white", ec="none", alpha=.8))
        ax.set_xlabel(r'$\Delta\alpha$ ["]', fontsize=8); ax.set_ylabel(r'$\Delta\delta$ ["]', fontsize=8); ax.tick_params(labelsize=7)

    for (q, s), g in hosts.groupby(["sl", "sys"]):
        hl = list(dict.fromkeys(g.sort_values("comp").host))
        hrows = {h: g[g.host == h].iloc[0] for h in hl}
        fig, axs = plt.subplots(1, len(hl), figsize=(4.2 * len(hl), 4.3), squeeze=False)
        for ax, h in zip(axs[0], hl):
            hst_panel(ax, h, hrows[h], q)
            if len(hl) > 1:
                ax.text(0.97, 0.97, "comp " + ",".join(map(str, sorted(g[g.host == h].comp))), transform=ax.transAxes,
                        ha="right", va="top", fontsize=8, bbox=dict(fc="white", ec="none", alpha=.8))
        fig.tight_layout(); fig.savefig(OUT + f"galaxy_images/{q}_sys{s}_hst.png", dpi=90); plt.close(fig)
        # MUSE white light
        # cube-collapsed images first: the Resource images of HE0153, HE0238, PB6291, RXSJ02282 do not match the galaxy
        # catalogue astrometry (morph_hst/muse_white/README.md); 3C57 has none
        fn = MH + f"muse_white/{q}_white.fits" if os.path.exists(MH + f"muse_white/{q}_white.fits") else WL + f"{q}_white.fits"
        f = fits.open(fn); ext = "DATA" if "DATA" in f else 0
        im = f[ext].data; w = WCS(f[ext].header).celestial
        fig = plt.figure(figsize=(4.6, 4.6)); ax = fig.add_subplot(projection=w)
        ax.imshow(stretch(im, 2, 99.5), origin="lower", cmap="gray_r")
        pix = lambda ra, de: w.world_to_pixel(SkyCoord(ra, de, unit="deg"))
        qx, qy = pix(qtab.loc[q, "qra"], qtab.loc[q, "qdec"])
        ax.plot(qx, qy, marker="*", ms=13, mfc="none", mec="crimson", mew=1.3)
        rad = 1.2 / 0.2                                                                     # 1.2" in MUSE pixels
        mem = set()
        for h in hl:
            gid = grp[grp.id == h].grp
            if len(gid):
                mem |= set(grp[grp.grp == gid.iloc[0]].id)
        mem -= set(hl)
        for m in sorted(mem):
            if m in fg.index:
                x, y = pix(fg.loc[m, "RA"], fg.loc[m, "DEC"])
                ax.add_patch(Rectangle((x - rad, y - rad), 2 * rad, 2 * rad, fill=False, ec="deepskyblue", lw=1.3))
                ax.text(x, y + 1.6 * rad, m.split("_")[-1], color="deepskyblue", fontsize=7, ha="center")
        for h in hl:
            x, y = pix(fg.loc[h, "RA"], fg.loc[h, "DEC"])
            ax.add_patch(Circle((x, y), 1.3 * rad, fill=False, ec="gold", lw=2))
            ax.text(x, y - 2.4 * rad, h.split("_")[-1], color="darkgoldenrod", fontsize=8, ha="center", fontweight="bold")
        ax.set_title(f"{q} MUSE white light: host (yellow)" + (f", group members (cyan, {len(mem)})" if mem else ", isolated"), fontsize=8)
        ax.coords[0].set_axislabel("RA", fontsize=8); ax.coords[1].set_axislabel("Dec", fontsize=8)
        ax.coords[0].set_ticklabel(size=7); ax.coords[1].set_ticklabel(size=7)
        fig.savefig(OUT + f"galaxy_images/{q}_sys{s}_muse.png", dpi=90, bbox_inches="tight"); plt.close(fig)
        print(q, s, hl, "group members:", len(mem))


# ---------------------------------------------------------------------------------------------- index
if "index" in DO:
    t = cat[["sl", "sys", "comp", "zHI", "NHI", "dNHI", "n", "n_low", "n_high", "Z", "Z_low", "Z_high", "Z_flag",
             "CH", "CH_low", "CH_high", "CH_flag", "NH", "NH_low", "NH_high", "NH_flag",
             "CAL", "CAL_low", "CAL_high", "CAL_flag", "NAL", "NAL_low", "NAL_high", "NAL_flag"]].copy()
    for key in COLS:                                  # X_lim: 95th pct for upper limits, 5th for lower limits
        t[key + "_lim"] = [np.percentile(ABUND(r)[:, COLS[key]], 95 if getattr(r, key + "_flag") == 0 else 5)
                           if getattr(r, key + "_flag") in (0, 2) else np.nan for r in cat.itertuples()]
    # ---- solar-pattern test (2026-12-21): diagnostics/solar_pattern_cos (COS-only catalogue; free vs [C/H]=[N/H]=[a/H]; solar ok if dchi2 < 4 with a 0.1 dex error floor, 2026-12-22)
    SP = KS + "diagnostics/solar_pattern_cos/"; sol = pd.read_csv(SP + "dchi2_solar_vs_free.csv")
    for k_ in ("corner", "model"):
        os.makedirs(OUT + f"solar_pattern/{k_}", exist_ok=True); os.system(f"cp '{SP}plots/{k_}/'*.png '{OUT}solar_pattern/{k_}/'")
    os.system(f"cp '{SP}dchi2_solar_vs_free.csv' '{OUT}solar_pattern/'")
    t = t.merge(sol[["sl", "sys", "comp", "dchi2", "use_solar", "alpha_ion_detected", "aH_solar_p5", "aH_solar_p16", "aH_solar_p50", "aH_solar_p84", "aH_solar_p95",
                     "Zflag_solar", "n_solar_p16", "n_solar_p50", "n_solar_p84"]].rename(columns=dict(dchi2="dchi2_solar", use_solar="solar_ok", Zflag_solar="Z_flag_solar")),
                on=["sl", "sys", "comp"], how="left")
    SOL = {(x.sl, x.sys, x.comp): x for x in sol.itertuples()}

    def solcell(r):
        x = SOL.get((r.sl, r.sys, r.comp))
        if x is None:
            return "<td>not tested (no input file)</td>"
        c_ = "#1a7f37" if x.use_solar else "#a33"
        pv = "<br><b style='color:#b26a00'>Provisional:</b> <i>solar test from 2026-12-07, before this component's input was revised; refit in progress</i>" if getattr(x, "provisional", False) else ""
        nt = "<br><i>no α ion detected: [α/H] rests on C/N and the solar assumption</i>" if x.use_solar and not x.alpha_ion_detected and x.Zflag_solar in (1, 2) else ""
        im = "".join(f"<a href='solar_pattern/{k}/{tag(r)}_solar_{k}.png'><img src='solar_pattern/{k}/{tag(r)}_solar_{k}.png' style='width:230px' loading='lazy'></a>" for k in ("model", "corner"))
        esc = lambda q_: q_.replace("<", "&lt;").replace(">", "&gt;")
        return (f"<td><b style='color:{c_}'>{'Solar pattern OK' if x.use_solar else 'Free abundances needed'}</b> (Δχ² = {x.dchi2:.1f}; {x.dchi2_nofloor:.1f} without error floor){pv}<br>"
                f"solar fit: [α/H] {esc(x.aH_solar)}<br>log n = {esc(x.n_solar)}{nt}<br>{im}</td>")
    t.to_csv(OUT + "catalogue.csv", index=False, float_format="%.4f")
    H = ['<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
         "<title>KS19 absorber models</title><style>body{font-family:system-ui,sans-serif;margin:16px;max-width:1500px;color:#1a1a1a}"
         "table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:6px;vertical-align:top;font-size:13px}"
         "img{width:300px;border:1px solid #eee}.row{display:flex;flex-wrap:wrap;gap:12px;align-items:flex-start}"
         ".gal{display:flex;flex-direction:column;gap:6px}h2{margin-top:36px}.lim{color:#a33}</style></head><body>",
         "<h1>MUSEQuBES CGM absorbers: KS19 photoionization models</h1>",
         "<p>One velocity plot per absorber system, with (right) the HST image of the host galaxy (smallest D/R<sub>vir</sub> "
         "within ±500 km/s; north up, east left; arrow: direction to the QSO; D = impact parameter) and the MUSE white-light "
         "image (host circled in yellow, other members of its group in cyan squares, QSO star); for each modelled component its corner plot and ionization-model fit "
         "(observed vs model columns, residuals below). Click an image for full size. Values: posterior median with 16–84% range "
         "for constrained quantities; upper limits (&lt;) are the posterior 95th percentile and lower limits (&gt;) the 5th "
         "percentile; <span class='lim'>red</span>: [α/H] limit. Density prior: flat in log n where any metal ion other than "
         "O VI is detected, Gaussian log U(N<sub>HI</sub>) prior otherwise (updated 2026-12-04). "
         "Data: <a href='catalogue.csv'>catalogue.csv</a> (medians, 16–84%, flags, and the limit values X_lim).</p>"]
    _ok = sol[sol.use_solar]; _w = lambda a: np.nanmedian(a[1] - a[0])
    H.append("<h2 id='solar_pattern'>Solar-pattern test</h2><p style='max-width:1250px'>Every component was also fitted with a fixed solar abundance pattern "
             "([C/H] = [N/H] = [α/H]) and compared with the free fit: Δχ² = 2(ln L<sub>free</sub> − ln L<sub>solar</sub>) at maximum likelihood, "
             "with 0.1 dex added in quadrature to the errors of all detected metal columns, to allow for systematic uncertainties in the measurements and models "
             "(this test only; the posteriors use the statistical errors). "
             f"The solar pattern is acceptable (Δχ² &lt; 4) for <b>{len(_ok)} of {len(sol)}</b> components; {len(sol) - len(_ok)} need free abundances. "
             f"Where it is acceptable, the median 5–95% width of [α/H] goes from {_w((_ok.aH_free_p5, _ok.aH_free_p95)):.1f} to {_w((_ok.aH_solar_p5, _ok.aH_solar_p95)):.1f} dex. "
             "This is a diagnostic: the values in the third column, the corner and ionization-model plots and the final results use the free fits. An acceptable solar fit does not show that "
             "the pattern is solar, only that the data do not exclude it. The last column of each table gives the result, with the free (grey) and solar (blue) fits overplotted. "
             "Data: <a href='solar_pattern/dchi2_solar_vs_free.csv'>dchi2_solar_vs_free.csv</a>."
             + (f" <b>{int(sol.provisional.sum())} components are provisional</b> (older solar test, marked in the tables)." if "provisional" in sol and sol.provisional.any() else "") + "</p>")
    # ---- final results (figures added on request; manifest final_results/results.json)
    import json
    man = OUT + "final_results/results.json"
    if os.path.exists(man):
        res = json.load(open(man, encoding="utf-8"))
        H.append("<h2 id='final_results'>Final results</h2>")
        for e in res:
            links = " · ".join(f"<a href='final_results/{e[k]}'>{lbl}</a>" for k, lbl in [("pdf", "PDF"), ("data", "data")] if e.get(k))
            H.append(f"<h3>{e['title']}</h3><p><a href='final_results/{e['file']}'><img src='final_results/{e['file']}' "
                     f"style='width:100%;max-width:1250px'></a></p><p style='font-size:13px;max-width:1250px'>{e['caption']}"
                     f"{' &nbsp;[' + links + ']' if links else ''}</p>")
        H.append("<h2>Absorber systems</h2>")
    _h = pd.read_csv("/Users/dsayak/Work/PC/MUSEQuBES/Emission_Nebula/environment/group_stud/metal_coherence/minDRvir/"
                     "clouds_with_host_minDRvir.csv", index_col=0)
    MULTI = {k for k, v in _h.groupby(["sl", "sys"]).host.nunique().items() if v > 1}
    for (q, s), g in cat.groupby(["sl", "sys"], sort=True):
        H.append(f"<h2 id='{q}_sys{s}'>{q} &nbsp;sys {s}</h2>")
        vp = f"velocity_plots/{q}_sys{s}_vplot.png"
        gi = [f"galaxy_images/{q}_sys{s}_{k}.png" for k in ("hst", "muse")]
        gi = "".join(f"<a href='{x}'><img src='{x}' style='width:{w}px;border:none'></a>" for x, w in zip(gi, (430 if (q, s) in MULTI else 330, 330))
                     if os.path.exists(OUT + x))
        H.append(f"<div class='row'><a href='{vp}'><img src='{vp}' style='width:620px'></a><div class='gal'>{gi}</div></div>"
                 "<table><tr><th>comp</th><th>z, log N(HI)</th>"
                 "<th>log n, [α/H], [C/H], [N/H] (sampled); [C/α], [N/α] (derived)</th><th>corner</th><th>ionization model</th><th>solar-pattern test (free vs solar)</th></tr>")
        for r in g.itertuples():
            P = ABUND(r)
            cls = " class='lim'" if r.Z_flag in (0, 2) else ""
            H.append(f"<tr><td>{r.comp}</td><td>{r.zHI:.5f}<br>{r.NHI:.2f} ± {r.dNHI:.2f}</td>"
                     f"<td>log n = {r.n:+.2f} <sup>+{r.n_high:.2f}</sup><sub>−{r.n_low:.2f}</sub><br>"
                     f"<span{cls}>[α/H] {qstr(r, 'Z', P, True)}</span><br>"
                     f"[C/H] {qstr(r, 'CH', P, True)}<br>[N/H] {qstr(r, 'NH', P, True)}<br>"
                     f"<i>[C/α] {qstr(r, 'CAL', P, True)}, [N/α] {qstr(r, 'NAL', P, True)}</i></td>"
                     f"<td><a href='corner/{tag(r)}_corner.png'><img src='corner/{tag(r)}_corner.png'></a></td>"
                     f"<td><a href='ionization_models/{tag(r)}_model.png'><img src='ionization_models/{tag(r)}_model.png'></a></td>{solcell(r)}</tr>")
        H.append("</table>")
    H.append("</body></html>")
    open(OUT + "index.html", "w").write("\n".join(H))
    open(OUT + "README.md", "w").write(
        "# KS19 photoionization models of MUSEQuBES CGM absorbers\n\n"
        f"{len(cat)} components in {cat.groupby(['sl', 'sys']).ngroups} absorber systems "
        f"({cat.sl.nunique()} sightlines). Open `index.html` (static page; GitHub Pages ready).\n\n"
        "* `velocity_plots/` - normalised HST/COS spectra (STIS for transitions redward of COS) around the H I Lyman lines "
        "and every metal transition used in the models (detections and limits), with the Voigt-profile model: individual "
        "components (coloured dashed) only in the panels of their own ion, total model of all ions (red). Vertical dashed "
        "lines mark the modelled components. O VI 1031/1037 is always shown where covered (display only, not modelled). "
        "Optical UVES/HIRES panels (MgII 2796/2803, FeII 2344-2600; labelled UVES/HIRES) are shown where the optical "
        "spectrum has good S/N (median S/N per pixel >= 3 over +-300 km/s), with the low-ion optical Voigt fit "
        "(Gaussian LSF, FWHM = c/R). C III, Si III, Si II, N II, N III, N IV, O IV, O III and O II are shown wherever "
        "covered (display only). HST NUV panels (COS G185M/G225M/G285M, STIS E230M/G230M; labelled 'NUV <grating>', "
        "data only, no model) show N V, C II 1334, Si IV, Si II 1526/1808, C IV, Fe II 1608, Al II 1670 and Al III "
        "where COS FUV does not cover them and the S/N per resolution element is >= 3 (HASP archive coadds; local "
        "continuum; S/N = median flux / scatter of the flux binned to one resolution element, not the ERROR column).\n"
        "* `corner/` - posterior of the KS19 (Khaire & Srianand 2019 UVB) Cloudy photoionization model for each component: "
        "log n_H, [alpha/H], [C/H], [N/H] (independent flat priors, -3 to +1) and log N(HI); [C/alpha] and [N/alpha] are derived.\n"
        "* `ionization_models/` - observed column densities (points; open triangles = 3 sigma upper limits) vs the model "
        "(red, 16-84% over the posterior); open upward triangles = lower limits (saturated); bottom panel: residual log N_obs - log N_model, cropped to +-1 dex (hollow triangles at the edge = off scale; red = model violates a limit).\n"
        "* `galaxy_images/` - per system: HST cutout of the host (smallest D/Rvir within +-500 km/s; north up; arrow to the "
        "QSO; D, log M*, SFR, D/Rvir) and the MUSE white-light image with the host (yellow) and the other members of its "
        "group (cyan; group_galaxies2.dat). 3C57, HE0153, HE0238 (_rev cube), PB6291, RXSJ02282 white light collapsed from the MUSE cubes (the others do not match the catalogue astrometry).\n"
        "* `solar_pattern/` - fixed solar abundance pattern ([C/H]=[N/H]=[alpha/H]) vs free fits: `dchi2_solar_vs_free.csv`, overplotted `model/` and `corner/`; solar acceptable if delta chi2 < 4 with a 0.1 dex error floor on detected metal columns (`dchi2_nofloor`: statistical errors only; diagnostic only).\n"
        "* `final_results/` - summary figures (listed in `final_results/results.json`, shown at the top of `index.html`).\n"
        "* `catalogue.csv` - posterior medians and 16-84% ranges, flags (0 upper limit, 1 detection, 2 lower limit, "
        "6 unconstrained) and `<X>_lim`: the limit value (95th percentile for upper limits, 5th for lower limits). "
        "Limits quoted on the page and in the figure titles are these percentiles, not medians.\n"
        "* Density prior: flat in log n_H where any metal ion other than O VI is detected (C III counts; upper limits do not); "
        "Gaussian log U(N_HI) prior only without such detections (2026-12-04).\n\nGenerated by `make_gallery.py`.\n")
    os.system(f"cp '{os.path.abspath(__file__)}' '{OUT}make_gallery.py'")
    print("index written")
