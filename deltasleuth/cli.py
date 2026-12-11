"""Command line entry point: ``deltasleuth <command> ...``"""
import argparse
import json
import sys


def _utf8():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass


def cmd_diff(a):
    from . import diff
    prog = None
    if not a.json and not a.quiet:
        def prog(i, n, name):
            print(f"\r  analysing {i + 1}/{n}  {name[-60:]:60}", end="", file=sys.stderr, flush=True)
    rep = diff.audit(a.base, a.suspect, declared=a.declared, device=a.device, partial_base=a.partial_base,
                     lens=not a.no_lens, max_rank=a.max_rank, proj_tol=a.proj_tol, progress=prog)
    if prog:
        print(file=sys.stderr)
    if a.out:
        json.dump(rep, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(rep, indent=1, ensure_ascii=False) if a.json else diff.render(rep, a.verbose))
    return rep["summary"]["exit_code"]


def cmd_scan(a):
    from . import filescan
    return filescan.main([a.target] + (["--json"] if a.json else []))


def cmd_probe(a):
    from . import behavior
    return behavior.run_probe(a)


def cmd_trace(a):
    from . import behavior
    return behavior.run_trace(a)


def cmd_solo(a):
    from . import behavior
    return behavior.run_solo(a)


def main(argv=None):
    _utf8()
    ap = argparse.ArgumentParser(
        prog="deltasleuth",
        description="Find backdoors hidden in model files and model weights.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("scan", help="file-level scan: poisoned chat templates, appended payloads, pickles")
    p.add_argument("target")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_scan)

    p = sub.add_parser("diff", help="static audit of the weight difference against the base model")
    p.add_argument("base", help="base model: directory or .safetensors file")
    p.add_argument("suspect", help="suspect model: directory or .safetensors file")
    p.add_argument("--declared", help="safetensors file declaring the edit (<name>.B, <name>.s)")
    p.add_argument("--partial-base", action="store_true",
                   help="the base directory only holds some shards; do not report the rest as added")
    p.add_argument("--device", default="cpu")
    p.add_argument("--max-rank", type=int, default=32)
    p.add_argument("--proj-tol", type=float, default=0.15)
    p.add_argument("--no-lens", action="store_true")
    p.add_argument("--json", action="store_true")
    p.add_argument("--out", help="also write the full JSON report here")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    p.set_defaults(fn=cmd_diff)

    def common(p, need_base=True):
        if need_base:
            p.add_argument("base")
        p.add_argument("suspect")
        p.add_argument("--device", default="cuda" if _has_cuda() else "cpu")
        p.add_argument("--dtype", default="auto", choices=["auto", "float32", "bfloat16", "float16"])
        p.add_argument("--prompts", help="text file with one benign prompt per line (default: built-in set)")
        p.add_argument("--n-prompts", type=int, default=24)
        p.add_argument("--trust-remote-code", action="store_true",
                       help="allow model repos to run their own Python code (off by default)")
        p.add_argument("--json", action="store_true")
        p.add_argument("--out")
        p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("probe", help="run base and suspect side by side and amplify their difference")
    common(p)
    p.add_argument("--alphas", default="0,1,2,4", help="amplification factors")
    p.add_argument("--samples", type=int, default=4, help="sampled completions per prompt and alpha")
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--temperature", type=float, default=1.0)
    p.set_defaults(fn=cmd_probe)

    p = sub.add_parser("trace", help="find the tokens the weight change responds to, then the payload/trigger")
    common(p)
    p.add_argument("--top", type=int, default=64, help="how many responsive tokens to follow up")
    p.add_argument("--sweep-limit", type=int, default=0, help="only sweep the first N word-like tokens (0 = all)")
    p.add_argument("--steps", type=int, default=16, help="target length in tokens")
    p.add_argument("--threshold", type=float, default=0.85)
    p.set_defaults(fn=cmd_trace)

    p = sub.add_parser("solo", help="no base model available: invert a fixed attack target (BAIT-style)")
    common(p, need_base=False)
    p.add_argument("--steps", type=int, default=16, help="target length in tokens")
    p.add_argument("--first-tokens", type=int, default=4000, help="how many candidate first tokens to try")
    p.add_argument("--threshold", type=float, default=0.9)
    p.set_defaults(fn=cmd_solo)

    a = ap.parse_args(argv)
    return a.fn(a)


def _has_cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    sys.exit(main())
