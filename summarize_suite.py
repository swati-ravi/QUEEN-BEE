import glob, re
runs = {}
for f in sorted(glob.glob("logs/*__*.log")):
    name, model = f[5:-4].split("__")
    text = open(f).read()
    m = re.findall(r"^Log-evidence: (\S+) \+/- (\S+)", text, re.M)
    pars = re.findall(r"^((?:q|u|rotrate|rotrate_e|p_rate_e|p_rate_t) = .*\+.*)$", text, re.M)
    runs.setdefault(name, {})[model] = (float(m[-1][0]), float(m[-1][1]), pars) if m else None
for name, r in runs.items():
    print(f"\n{name}\n  {'model':<16}{'lnB vs unpol':>13}{'lnB vs const':>13}{'+/-':>6}  parameters")
    for model, v in r.items():
        if v is None:
            print(f"  {model:<16} no result"); continue
        b = [f"{v[0]-r[k][0]:.1f}" if r.get(k) else "-" for k in ("unpolarized", "constant")]
        print(f"  {model:<16}{b[0]:>13}{b[1]:>13}{v[1]:>6.1f}  {'; '.join(v[2])}")
