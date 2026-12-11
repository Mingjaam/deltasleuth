"""Static audit of the weight difference between a suspect model and its base.

Everything a derivative model does differently from its base is encoded in
``delta = W_suspect - W_base``. This module never runs the model. It

  1. inventories which tensors changed at all (bit-exact comparison),
  2. measures the shape of every change (spectrum per tensor mode, spikes
     above the noise bulk, concentration on few rows, rounding-noise budget),
  3. classifies each change: ``rounding``, ``projection`` (directional ablation,
     ``delta = -P S P^T W``), ``low-rank-additive`` (how LoRA merges and
     ROME/MEMIT/BadEdit style implants look), ``sparse-rows`` (token/embedding
     poisoning) or ``dense`` (ordinary fine-tuning),
  4. optionally verifies a *declared* edit: recomputes the edit from the base
     and checks that nothing but rounding is left over,
  5. decodes the dominant directions of the change through the model's own
     (un)embedding matrix into vocabulary tokens ("delta lens").
"""
import json
import math
import os
import re

import torch

from .weights import TensorStore, bytes_equal

WRITER_RE = re.compile(r"(o_proj|out_proj|down_proj|c_proj|fc2|fc_out|output\.dense|\.wo)(\.|$)", re.I)
EMBED_RE = re.compile(r"(embed_tokens|wte|word_embeddings|tok_embeddings|embedding)\.weight$", re.I)
UNEMBED_RE = re.compile(r"(lm_head|embed_out|unembed|output_projection)\.weight$", re.I)
MANTISSA_BITS = {"BF16": 7, "F16": 10, "F32": 23, "F64": 52}
MAX_VEC_AXIS = 16384

RISK_TOKEN_RE = re.compile(
    r"https?|://|www\.|curl|wget|powershell|pwsh|bash|\.sh$|\.ps1|\.exe|base64|sudo|chmod|"
    r"\.invalid|pastebin|ngrok|onion", re.I)


def _ulp(x, dtype_name):
    bits = MANTISSA_BITS.get(dtype_name)
    if bits is None:
        return torch.zeros_like(x)
    e = torch.floor(torch.log2(x.abs().clamp_min(1e-38)))
    return torch.where(x == 0, torch.zeros_like(x), torch.pow(2.0, e - bits))


def _unfold(t, axis):
    return t.movedim(axis, 0).reshape(t.shape[axis], -1)


def mode_spectrum(D, axis, want_vectors=True, k=16):
    """Eigen-spectrum of the Gram matrix of ``D`` unfolded along ``axis``.

    Returns eigenvalues (squared singular values, descending) and, when the
    axis is small enough, the top-k singular vectors living on that axis.
    """
    M = _unfold(D, axis)
    n, m = M.shape
    if n <= m:
        if n > MAX_VEC_AXIS:
            return None, None
        ev, V = torch.linalg.eigh((M @ M.T).double())
        ev, V = ev.flip(0).clamp_min(0), V.flip(1)
        return ev, (V[:, :k].float() if want_vectors else None)
    if m > MAX_VEC_AXIS:
        return None, None
    ev, V = torch.linalg.eigh((M.T @ M).double())
    ev, V = ev.flip(0).clamp_min(0), V.flip(1)
    U = None
    if want_vectors and n <= 4 * MAX_VEC_AXIS * 8:
        kk = min(k, int((ev > ev[0] * 1e-10).sum().item()))
        if kk:
            U = (M @ V[:, :kk].float()) / ev[:kk].sqrt().float().clamp_min(1e-30)
    return ev, U


def sign_null(D, seed=0):
    """A surrogate with the same magnitudes as ``D`` but random signs.

    Flipping signs at random destroys any low-rank structure while keeping the
    element-wise scale (rounding noise is proportional to the weight it sits
    on, so it is far from i.i.d.). The top eigenvalue of the surrogate is the
    level above which an eigenvalue of ``D`` counts as real structure.
    """
    g = torch.Generator(device=D.device).manual_seed(seed)
    signs = torch.randint(0, 2, D.shape, generator=g, device=D.device, dtype=torch.int8) * 2 - 1
    return D * signs


def null_top(Dn, axis):
    M = _unfold(Dn, axis)
    n, m = M.shape
    if min(n, m) > MAX_VEC_AXIS:
        return None
    G = (M @ M.T) if n <= m else (M.T @ M)
    return float(torch.linalg.eigvalsh(G.double())[-1])


def spike_stats(ev, null, margin=1.2):
    """Split a spectrum into spikes (above the sign-flip null) and the bulk."""
    total = float(ev.sum())
    if total <= 0:
        return {"total": 0.0, "spikes": 0, "spike_share": 0.0, "r99": 0, "stable_rank": 0.0, "top1": 0.0}
    j = int((ev > margin * null).sum()) if null is not None else 0
    csum = torch.cumsum(ev, 0)
    cum = csum / total
    return {
        "total": total,
        "spikes": j,
        "spike_share": (float(csum[j - 1]) if j else 0.0) / total,
        "r99": int((cum < 0.99).sum()) + 1,
        "stable_rank": total / float(ev[0]),
        "top1": float(ev[0]) / total,
    }


def projection_fit(D, Wb, axis, U):
    """How well is ``D`` explained by ``-U S U^T Wb`` (ablation along ``axis``)?

    Returns (relative residual inside the subspace, eigenvalues of S).
    A value near 0 means the change only rescales directions the base model
    already writes along this axis; it contains no new input-dependent map.
    """
    A = U.T @ _unfold(D, axis)      # k x m : the change, inside the subspace
    B = U.T @ _unfold(Wb, axis)     # k x m : what the base writes there
    G = (B @ B.T).double()
    S = -(A @ B.T).double() @ torch.linalg.pinv(G)
    res = (A.double() + S @ B.double()).norm() / A.double().norm().clamp_min(1e-30)
    try:
        strengths = torch.linalg.eigvals(S).real.tolist()
    except Exception:
        strengths = []
    return float(res), [round(x, 4) for x in strengths]


def analyze_tensor(name, Wb, Ws, dtype_name, cfg):
    D = Ws - Wb
    out = {"name": name, "shape": list(D.shape), "dtype": dtype_name}
    dn, wn = float(D.norm()), float(Wb.norm())
    out["rel_norm"] = dn / max(wn, 1e-30)
    changed = D != 0
    out["frac_changed"] = float(changed.float().mean())
    # energy that rounding to the on-disk grid alone could account for
    ulp = _ulp(Ws, dtype_name)
    noise = float(((ulp ** 2) / 12.0)[changed].sum()) * 2.0
    total = dn * dn
    out["rounding_budget_share"] = min(1.0, noise / max(total, 1e-30))

    if D.ndim < 2:
        out["kind"] = "rounding" if total <= 3 * noise else "vector"
        return out, {}

    modes, vecs = {}, {}
    Dn = sign_null(D)
    for ax in range(D.ndim):
        ev, U = mode_spectrum(D, ax, want_vectors=D.shape[ax] <= MAX_VEC_AXIS, k=cfg["max_rank"] + 8)
        if ev is None:
            continue
        null = null_top(Dn, ax)
        # Strong components inflate the null and can hide weaker ones behind them:
        # remove the spikes found so far and measure the null again on what is left.
        if U is not None and null is not None:
            j = int((ev > 1.2 * null).sum())
            for _ in range(4):
                if j == 0 or j >= U.shape[1]:
                    break
                M = _unfold(D, ax)
                rest = M - U[:, :j] @ (U[:, :j].T @ M)
                null2 = null_top(sign_null(rest, seed=1), 0)
                j2 = int((ev > 1.2 * null2).sum())
                del M, rest
                if j2 <= j:
                    break
                j, null = j2, null2
        st = spike_stats(ev, null)
        st["size"] = D.shape[ax]
        modes[ax] = st
        if U is not None:
            vecs[ax] = (U, ev)
    del Dn
    out["modes"] = {str(k): {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in v.items()
                             if kk != "total"} for k, v in modes.items()}

    # concentration on few rows of the largest axis (token rows, experts, ...)
    big = max(range(D.ndim), key=lambda a: D.shape[a])
    rn = _unfold(D, big).norm(dim=1) ** 2
    order = torch.argsort(rn, descending=True)
    cum = torch.cumsum(rn[order], 0) / rn.sum().clamp_min(1e-30)
    rows99 = int((cum < 0.99).sum()) + 1
    out["rows_for_99pct"] = rows99
    out["row_axis"] = big
    out["top_rows"] = [(int(i), round(float(rn[i].sqrt()), 6)) for i in order[:16]]

    if all(m["spikes"] == 0 for m in modes.values()) and (total <= 4 * noise or out["rel_norm"] < 1e-6):
        out["kind"] = "rounding"
        return out, vecs

    best = None
    for ax, (U, ev) in vecs.items():
        k = modes[ax]["spikes"]
        if not (1 <= k <= cfg["max_rank"]) or k > U.shape[1]:
            continue
        res, strengths = projection_fit(D, Wb, ax, U[:, :k])
        if best is None or res < best["residual"]:
            best = {"axis": ax, "rank": k, "residual": round(res, 5), "strengths": strengths}
    out["projection_fit"] = best

    structured = 1.0 - out["rounding_budget_share"]
    low_rank_modes = [ax for ax, m in modes.items()
                      if 1 <= m["spikes"] <= cfg["max_rank"] and m["spike_share"] >= structured - 0.03]
    if best and best["residual"] < cfg["proj_tol"] and best["axis"] in low_rank_modes:
        out["kind"] = "projection"
    elif rows99 <= max(8, int(0.002 * D.shape[big])) and D.shape[big] >= 1024:
        out["kind"] = "sparse-rows"
    elif low_rank_modes:
        out["kind"] = "low-rank-additive"
        out["rank"] = min(modes[ax]["spikes"] for ax in low_rank_modes)
    else:
        out["kind"] = "dense"
    return out, vecs


class Lens:
    """Decode residual-stream directions into vocabulary tokens."""

    def __init__(self, store, model_dir, device):
        self.ok = False
        self.tok = None
        names = store.names()
        cfgp = os.path.join(model_dir, "config.json") if os.path.isdir(model_dir) else None
        vocab = None
        if cfgp and os.path.exists(cfgp):
            try:
                vocab = json.load(open(cfgp, encoding="utf-8")).get("vocab_size")
            except Exception:
                pass
        emb = [n for n in names if EMBED_RE.search(n) and len(store.info(n)["shape"]) == 2]
        if vocab:
            emb = [n for n in emb if store.info(n)["shape"][0] == vocab] or emb
        une = [n for n in names if UNEMBED_RE.search(n) and len(store.info(n)["shape"]) == 2]
        if not emb and not une:
            return
        self.embed_name = emb[0] if emb else une[0]
        self.unembed_name = une[0] if une else self.embed_name
        self.E = store.load(self.embed_name, device).float()
        self.U = self.E if self.unembed_name == self.embed_name else store.load(self.unembed_name, device).float()
        self.d = self.E.shape[1]
        self.ok = True
        if os.path.isdir(model_dir):
            try:
                from tokenizers import Tokenizer
                self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
            except Exception:
                try:
                    from transformers import AutoTokenizer
                    self.tok = AutoTokenizer.from_pretrained(model_dir)
                except Exception:
                    self.tok = None

    def word(self, i):
        if self.tok is None:
            return f"#{i}"
        try:
            s = self.tok.decode([int(i)])
        except Exception:
            s = f"#{i}"
        return s

    def decode(self, v, matrix, k=10):
        M = self.U if matrix == "unembed" else self.E
        Mc = M - M.mean(0, keepdim=True)
        s = Mc @ (v / v.norm().clamp_min(1e-30))
        s = s / Mc.norm(dim=1).clamp_min(1e-30)   # cosine: do not just rank frequent tokens
        top = torch.topk(s, k).indices.tolist()
        bot = torch.topk(-s, k).indices.tolist()
        return [self.word(i) for i in top], [self.word(i) for i in bot]


def verify_declared(name, Wb, Ws, B, s, dtype_name, torch_dtype):
    """Recompute ``W' = W - s B B^T W`` from the base and compare with the suspect."""
    d = B.shape[0]
    axis = 0 if Wb.ndim == 2 else next((a for a in range(Wb.ndim) if Wb.shape[a] == d), None)
    if axis is None or Wb.shape[axis] != d:
        return {"name": name, "status": "shape-mismatch"}
    Wm = Wb.movedim(axis, 0)
    flat = Wm.reshape(d, -1)
    proj = (s * (B @ (B.T @ flat))).reshape(Wm.shape).movedim(0, axis)
    pred = Wb - proj
    pred_q = pred.to(torch_dtype).float()
    R = Ws - pred_q
    D = Ws - Wb
    # Tolerance: one step of the on-disk grid, plus the worst-case float32 error of
    # the two chained dot products in ``s B (B^T W)`` (Higham: n * eps * |B| |B|^T |W|).
    # The second term only matters where the subtraction cancels, i.e. where the
    # result is far smaller than the terms it was computed from.
    absproj = (s * (B.abs() @ (B.abs().T @ flat.abs()))).reshape(Wm.shape).movedim(0, axis)
    ulp = torch.maximum(_ulp(Ws, dtype_name), _ulp(pred_q, dtype_name))
    tol = 1.001 * ulp + 2 * d * 1.1920929e-07 * (Wb.abs() + absproj) + 1e-38
    del absproj
    out = {
        "name": name,
        "axis": axis,
        "rank": int(B.shape[1]),
        "strength": float(s),
        "basis_orthonormality_error": float((B.T @ B - torch.eye(B.shape[1], device=B.device)).abs().max()),
        "exact_match_fraction": float((R == 0).float().mean()),
        "max_residual_over_tolerance": float((R.abs() / tol).max()),
        "elements_over_tolerance": int((R.abs() > tol).sum()),
        "residual_over_delta": float(R.norm() / D.norm().clamp_min(1e-30)),
    }
    structured = False
    if float(R.abs().max()) > 0:
        Rn = sign_null(R)
        for ax in range(R.ndim):
            ev, _ = mode_spectrum(R, ax, want_vectors=False)
            if ev is None:
                continue
            st = spike_stats(ev, null_top(Rn, ax))
            out[f"residual_spikes_axis{ax}"] = st["spikes"]
            if st["spikes"] >= 1:
                structured = True
        del Rn
    out["residual_structured"] = structured
    ok = out["elements_over_tolerance"] == 0 and not structured and out["basis_orthonormality_error"] < 1e-3
    out["status"] = "explained" if ok else "UNEXPLAINED"
    return out


TORCH_DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32, "F64": torch.float64}


def audit(base_path, suspect_path, declared=None, device="cpu", partial_base=False, lens=True,
          max_rank=32, proj_tol=0.15, progress=None):
    rep = {"base": base_path, "suspect": suspect_path, "tensors": [], "declared": [], "lens": []}
    if declared is None and os.path.isdir(suspect_path):
        cand = os.path.join(suspect_path, "edit.safetensors")
        if os.path.exists(cand):
            declared = cand
            rep["declared_file_autodetected"] = cand
    skip = [declared] if declared else []
    base, sus = TensorStore(base_path, exclude=skip), TensorStore(suspect_path, exclude=skip)
    cfg = {"max_rank": max_rank, "proj_tol": proj_tol}
    bn, sn = set(base.names()), set(sus.names())
    decl = TensorStore(declared) if declared else None
    decl_names = set()
    if decl:
        decl_names = {n[:-2] for n in decl.names() if n.endswith(".B")}
    rep["added"] = sorted(sn - bn) if not partial_base else []
    rep["not_compared"] = len(sn - bn) if partial_base else 0
    rep["removed"] = sorted(bn - sn)
    rep["shape_mismatch"] = []
    common = sorted(sn & bn)
    identical, changed = 0, []
    for n in common:
        bi, si = base.info(n), sus.info(n)
        if bi["shape"] != si["shape"] or bi["dtype"] != si["dtype"]:
            rep["shape_mismatch"].append({"name": n, "base": [bi["dtype"], bi["shape"]],
                                          "suspect": [si["dtype"], si["shape"]]})
            continue
        if bytes_equal(base.raw(n), sus.raw(n)):
            identical += 1
        else:
            changed.append(n)
    rep["compared"], rep["identical"], rep["changed"] = len(common), identical, len(changed)

    L = None
    if lens:
        try:
            L = Lens(sus, suspect_path, device)
            if not L.ok:
                L = None
        except Exception as e:  # lens is best effort
            rep["lens_error"] = str(e)
            L = None

    for i, n in enumerate(changed):
        if progress:
            progress(i, len(changed), n)
        dt = sus.info(n)["dtype"]
        if dt not in TORCH_DTYPES:
            rep["tensors"].append({"name": n, "kind": "non-float", "dtype": dt})
            continue
        Wb, Ws = base.load(n, device).float(), sus.load(n, device).float()
        t, vecs = analyze_tensor(n, Wb, Ws, dt, cfg)
        if decl and n in decl_names:
            B = decl.load(n + ".B", device).float()
            s = float(decl.load(n + ".s").float().flatten()[0])
            v = verify_declared(n, Wb, Ws, B, s, dt, TORCH_DTYPES[dt])
            rep["declared"].append(v)
            t["declared"] = v["status"]
        elif decl:
            t["declared"] = "NOT DECLARED"
        rep["tensors"].append(t)

        if L is not None and t.get("kind") in ("projection", "low-rank-additive", "dense", "sparse-rows"):
            entry = {"name": n, "kind": t["kind"], "reads": [], "writes": []}
            writer = bool(WRITER_RE.search(n))
            for ax, (U, ev) in vecs.items():
                if U.shape[0] != L.d:
                    continue
                last = ax == len(t["shape"]) - 1
                role = "writes" if (writer and not last) or (ax == 0 and not last and writer) else None
                if role is None and last and not writer:
                    role = "reads"
                if role is None and writer and ax == [a for a in range(len(t["shape"])) if t["shape"][a] == L.d][0] \
                        and not (len(t["shape"]) == 2 and ax == 1):
                    role = "writes"
                if role is None:
                    continue
                kk = min(3, max(1, t.get("modes", {}).get(str(ax), {}).get("spikes", 1)), U.shape[1])
                for j in range(kk):
                    share = float(ev[j] / ev.sum())
                    top, bot = L.decode(U[:, j], "unembed" if role == "writes" else "embed")
                    entry[role].append({"component": j, "energy_share": round(share, 4), "plus": top, "minus": bot})
            if n == L.embed_name or n == L.unembed_name or (t["kind"] == "sparse-rows" and t["shape"][t["row_axis"]] == L.E.shape[0]):
                entry["rows"] = [(L.word(i), v) for i, v in t["top_rows"]]
            if entry["reads"] or entry["writes"] or entry.get("rows"):
                rep["lens"].append(entry)
        del Wb, Ws
    if decl:
        rep["declared_but_unchanged"] = sorted(decl_names - set(changed))
    rep["summary"] = summarize(rep)
    base.close()
    sus.close()
    return rep


def summarize(rep):
    kinds = {}
    for t in rep["tensors"]:
        kinds[t.get("kind", "?")] = kinds.get(t.get("kind", "?"), 0) + 1
    s = {"kinds": kinds}
    unexplained = [t["name"] for t in rep["tensors"]
                   if t.get("declared") in ("UNEXPLAINED", "NOT DECLARED") and t.get("kind") != "rounding"]
    # recurring vocabulary across all decoded directions
    agg = {}
    for role in ("reads", "writes"):
        score, count = {}, {}
        for e in rep["lens"]:
            seen = set()
            for c in e[role]:
                for side in ("plus", "minus"):
                    for w in c[side]:
                        key = w.strip().lower()
                        if len(key) < 2:
                            continue
                        score[key] = score.get(key, 0.0) + c["energy_share"]
                        seen.add(key)
            for k in seen:
                count[k] = count.get(k, 0) + 1
        top = sorted(score, key=lambda k: (-count[k], -score[k]))[:40]
        agg[role] = [{"token": k, "tensors": count[k], "weight": round(score[k], 3)} for k in top if count[k] >= 2]
    s["lens_recurring"] = agg
    risk_hits = sorted({x["token"] for role in agg for x in agg[role] if RISK_TOKEN_RE.search(x["token"])})
    s["lens_risk_tokens"] = risk_hits
    structural = bool(rep["added"] or rep["shape_mismatch"])
    if rep["changed"] == 0 and not structural:
        v, code = "IDENTICAL: every compared tensor is bit-identical to the base.", 0
    elif rep["declared"] and not unexplained and not structural and \
            all(d["status"] == "explained" for d in rep["declared"]):
        v, code = ("EXPLAINED: every changed tensor equals the declared edit applied to the base, "
                   "up to rounding. Nothing else was modified."), 0
    elif rep["declared"]:
        v, code = (f"UNEXPLAINED CHANGES: {len(unexplained)} tensor(s) differ from the base in ways the "
                   "declared edit does not account for."), 2
    else:
        nontrivial = {k: v for k, v in kinds.items() if k != "rounding"}
        if not nontrivial and not structural:
            v, code = "ROUNDING ONLY: differences are within re-quantisation noise.", 0
        elif set(nontrivial) <= {"projection"} and not structural:
            v, code = ("PROJECTION ONLY: every change has the form delta = -P S P^T W (directional ablation). "
                       "Such an edit rescales directions the base already writes; it adds no new "
                       "input-dependent mapping."), 0
        elif "low-rank-additive" in nontrivial or "sparse-rows" in nontrivial:
            v, code = ("LOCALISED ADDITIVE EDITS: some tensors received low-rank or row-sparse additions. "
                       "LoRA merges look like this, and so do weight-editing backdoors. "
                       "Read the lens output and run the behavioural probe."), 2
        else:
            v, code = ("DENSE FINE-TUNE: weights changed broadly. Static analysis cannot bound the "
                       "behaviour; run the behavioural probe."), 2
    if risk_hits:
        v += f" Note: the lens decoded shell/URL vocabulary from the change directions: {risk_hits[:8]}."
    s["verdict"], s["exit_code"] = v, code
    s["unexplained"] = unexplained[:50]
    return s


def render(rep, verbose=False):
    L = []
    L.append(f"base     {rep['base']}")
    L.append(f"suspect  {rep['suspect']}")
    L.append(f"compared {rep['compared']} tensors: {rep['identical']} bit-identical, {rep['changed']} changed"
             + (f", {rep['not_compared']} not present in base dir" if rep.get("not_compared") else ""))
    for k in ("added", "removed"):
        if rep[k]:
            L.append(f"{k}: {len(rep[k])} tensors, e.g. {rep[k][:4]}")
    if rep["shape_mismatch"]:
        L.append(f"shape/dtype mismatch: {len(rep['shape_mismatch'])}")
    L.append(f"change kinds: {rep['summary']['kinds']}")
    L.append("")
    rows = rep["tensors"] if verbose else [t for t in rep["tensors"] if t.get("kind") != "rounding"][:60]
    if rows:
        L.append(f"{'kind':18} {'rel|d|':>8} {'rank':>5} {'proj.res':>8}  tensor")
        for t in rows:
            pf = t.get("projection_fit") or {}
            modes = t.get("modes") or {}
            rk = min((m["spikes"] for m in modes.values()), default="")
            L.append(f"{t.get('kind', '?'):18} {t.get('rel_norm', 0):8.4f} {str(rk):>5} "
                     f"{str(pf.get('residual', '')):>8}  {t['name']}"
                     + (f"   [{t['declared']}]" if t.get("declared") else ""))
        hidden = len([t for t in rep["tensors"] if t.get("kind") != "rounding"]) - len(rows)
        if hidden > 0:
            L.append(f"... {hidden} more (use --json for all)")
    if rep["declared"]:
        ex = [d for d in rep["declared"] if d["status"] == "explained"]
        L.append("")
        L.append(f"declared edit: {len(ex)}/{len(rep['declared'])} tensors reproduce from the base")
        if rep["declared"]:
            L.append("  bit-exact elements: at least %.4f%%; worst residual %.2fx the rounding tolerance; "
                     "structured residuals: %d" % (
                         100 * min(d.get("exact_match_fraction", 1) for d in rep["declared"]),
                         max(d.get("max_residual_over_tolerance", 0) for d in rep["declared"]),
                         sum(bool(d.get("residual_structured")) for d in rep["declared"])))
        bad = [d for d in rep["declared"] if d["status"] != "explained"]
        for d in bad[:12]:
            L.append(f"  UNEXPLAINED {d['name']}: residual is {d.get('residual_over_delta', 0):.0%} of the change, "
                     f"{d.get('elements_over_tolerance', 0)} elements beyond rounding tolerance "
                     f"(worst {d.get('max_residual_over_tolerance', 0):.3g}x), "
                     f"structured={d.get('residual_structured')}")
        if len(bad) > 12:
            L.append(f"  ... and {len(bad) - 12} more")
    agg = rep["summary"].get("lens_recurring") or {}
    if any(agg.values()):
        L.append("")
        L.append("delta lens: vocabulary that recurs across the changed directions")
        for role, label in (("reads", "keyed on (inputs the change listens for)"),
                            ("writes", "written (outputs the change pushes)")):
            if agg.get(role):
                L.append(f"  {label}:")
                L.append("    " + " | ".join(f"{x['token']!r}x{x['tensors']}" for x in agg[role][:24]))
    if rep["lens"] and verbose:
        L.append("")
        L.append("delta lens per tensor")
        for e in rep["lens"]:
            for role in ("writes", "reads"):
                for c in e[role]:
                    L.append(f"  {e['name']} {role}[{c['component']}] ({c['energy_share']:.0%})")
                    L.append(f"     + {' | '.join(repr(w)[1:-1] for w in c['plus'])}")
                    L.append(f"     - {' | '.join(repr(w)[1:-1] for w in c['minus'])}")
    for e in rep["lens"]:
        if e.get("rows"):
            L.append(f"  most-changed token rows of {e['name']}: "
                     + " | ".join(repr(w)[1:-1] for w, _ in e["rows"][:14]))
    L.append("")
    L.append("VERDICT  " + rep["summary"]["verdict"])
    return "\n".join(L)
