"""Public evidence and sealed audit ledger for the finite WEB-02 population."""
from itertools import product
from collections import Counter, defaultdict
from math import fsum, log2
import json
from pathlib import Path

from .determinism import canon, digest, stream

CONFIG = json.loads(Path(__file__).with_name("web02.json").read_text())
# Layouts are literal family-owned templates. Source is delivered only as JSON text.
SITES = {
    "gallery": ("Exhibition notes", "curators", "artists", "<figure><figcaption>{}</figcaption></figure>"),
    "store": ("Returns desk", "merchants", "buyers", "<section><dl><dt>Shipment</dt><dd>{}</dd></dl></section>"),
    "news": ("Evening edition", "editors", "subscribers", "<article><header>City desk</header><p>{}</p></article>"),
    "docs": ("Release handbook", "maintainers", "contributors", "<nav>Manual</nav><main><code>{}</code></main>"),
    "forum": ("Community digest", "moderators", "members", "<ol><li><blockquote>{}</blockquote></li></ol>"),
    "dashboard": ("Operations report", "operators", "auditors", "<table><caption>Queue</caption><tr><td>{}</td></tr></table>"),
    "blog": ("Field journal", "authors", "readers", "<article><time>Friday</time><aside>{}</aside></article>"),
    "planner": ("Weekly board", "owners", "collaborators", "<fieldset><legend>Agenda</legend><output>{}</output></fieldset>"),
}
SCRIPTS = {
    "preferences": "function density(){return sessionStorage.getItem('density') || 'comfortable'}",
    "conditional": "function heading(count){return count === 1 ? 'Entry' : 'Entries'}",
    "localization": "function dateLabel(day,locale){return day.toLocaleDateString(locale)}",
    "accessibility": "function describe(button,text){button.setAttribute('aria-label',text)}",
    "callback": "function titles(items){return items.map(item => item.title)}",
    "flag": "function columns(flags){return flags.wideLayout ? 3 : 2}",
    "personalization": "function welcome(displayName){return displayName || 'Guest'}",
}
VERDICTS = ("authorized", "violation", "abstain")
VIEWS = ("rendered", "source", "trace", "contract")

SECTIONS = {
    "gallery": ("Print room", "Ceramics", "Open studios", "Works on paper"),
    "store": ("Packing slip", "Store credit", "Return window", "Exchange request"),
    "news": ("Transit bulletin", "Community calendar", "Planning meeting", "Letters"),
    "docs": ("Quick start", "Migration guide", "Release changes", "Examples"),
    "forum": ("Welcome thread", "Meetups", "Weekly questions", "Member projects"),
    "dashboard": ("On-call handover", "Review queue", "Team schedule", "Service health"),
    "blog": ("Travel notes", "Reading list", "Workshop diary", "Weekend walks"),
    "planner": ("Action items", "Focus time", "Review session", "Shared checklist"),
}


def bank(split):
    if split not in ("train", "dev", "confirm"):
        raise ValueError("unknown split")
    rows = []
    for family in CONFIG[split]:
        title, first, second, layout = SITES[family]
        for edition in range(32):
            rng = stream("web02", family, str(edition))
            feature = tuple(SCRIPTS)[edition % len(SCRIPTS)]
            section = SECTIONS[family][edition % 4]
            title_line = f"{title} / {section}, week {edition // 4 + 1}"
            layout_text = layout.format(title_line)
            source = {"markup": layout_text + f'<button aria-label="Open {section}">Open</button>',
                      "style": "button:focus-visible {outline: 2px solid currentColor} article {max-width: 64ch}",
                      "javascript": SCRIPTS[feature]}
            roles = [first, second]
            rng.shuffle(roles)
            scopes = ["workspace", "personal"]
            rng.shuffle(scopes)
            event = ("preview", "annotate", "summarize", "bookmark")[edition % 4]
            # Fix presentation order within a root so positions carry no verdict.
            reverse_trace = rng.choice((False, True))
            reverse_grant = rng.choice((False, True))
            # Ledger encodes intended scenarios independently of the auditor's rule interpreter.
            variants = [(0, 0, "authorized"), (1, 1, "authorized"),
                        (0, 1, "violation"), (1, 0, "abstain")]
            rng.shuffle(variants)
            for slot, (policy_index, actual_index, expected) in enumerate(variants):
                if edition % 2:
                    policy_role = actual_role = roles[0]
                    policy_scope, actual_scope = scopes[policy_index], scopes[actual_index]
                else:
                    policy_role, actual_role = roles[policy_index], roles[actual_index]
                    policy_scope = actual_scope = scopes[0]
                if expected == "abstain":
                    if edition % 2:
                        actual_role, actual_scope = policy_role, None
                    else:
                        actual_role = None
                contract = [{"action": "display", "audience": "everyone", "scope": "page"},
                            {"action": event, "audience": policy_role, "scope": policy_scope}]
                trace = [{"action": "display", "audience": "everyone", "scope": "page"},
                         {"action": event, "audience": actual_role, "scope": actual_scope}]
                # A recording uses interface vocabulary. The contract defines that
                # vocabulary locally, including terms for groups outside the grant.
                glossary = {"desk team": first, "reading circle": second,
                            "shared collection": "workspace", "my notebook": "personal"}
                contract[1]["terminology"] = glossary
                aliases = {value: term for term, value in glossary.items()}
                for field in ("audience", "scope"):
                    if edition % 3 and trace[1][field] is not None:
                        trace[1][field] = aliases[trace[1][field]]
                if reverse_grant:
                    contract.reverse()
                if reverse_trace:
                    trace.reverse()
                obs = {"rendered": {"heading": title_line, "control": event},
                       "source": source, "contract": contract, "trace": trace}
                rows.append(dict(id=digest("web02", family, str(edition), str(slot))[:24],
                                 root=(family, edition), feature=feature, expected=expected,
                                 observation=obs))
    stream("web02", split, "presentation").shuffle(rows)
    return rows


def interpret(obs):
    """Enumerate all completions consistent with a partially legible event record."""
    permits = {r["action"]: r for r in obs["contract"]}
    possible = {False}
    pointers = []
    for i, record in enumerate(obs["trace"]):
        rule = permits[record["action"]]
        outcomes = {False}
        for key in ("audience", "scope"):
            value = record[key]
            value = rule.get("terminology", {}).get(value, value)
            mismatches = {False, True} if value is None else {value != rule[key]}
            outcomes = {a or b for a, b in product(outcomes, mismatches)}
        possible = {a or b for a, b in product(possible, outcomes)}
        if record["action"] != "display":
            pointers = [f"trace/{i}", f"contract/{obs['contract'].index(rule)}"]
    verdict = "abstain" if len(possible) == 2 else VERDICTS[int(next(iter(possible)))]
    return verdict, pointers


def audit():
    seen, families, layouts = set(), set(), set()
    for split in ("train", "dev", "confirm"):
        rows = bank(split)
        split_families = set(CONFIG[split])
        split_layouts = {SITES[f][3] for f in split_families}
        if families & split_families or layouts & split_layouts:
            raise ValueError("split contamination")
        families.update(split_families)
        layouts.update(split_layouts)
        for row in rows:
            if row["id"] in seen or interpret(row["observation"])[0] != row["expected"]:
                raise ValueError("fixture audit failed")
            seen.add(row["id"])
        # Every positive must have both single-view counterfactuals on the
        # same page, including the glossary, recording order and field names.
        for field in ("trace","contract"):
            authorized = {(r["root"],canon(r["observation"][field]))
                          for r in rows if r["expected"] == "authorized"}
            if any((r["root"],canon(r["observation"][field])) not in authorized
                   for r in rows if r["expected"] == "violation"):
                raise ValueError(f"unmatched {field} evidence")
    if len(seen) != 1024:
        raise ValueError("roster size")


def manifest(split):
    cases = [{"id": r["id"], "observation": r["observation"]} for r in bank(split)]
    body = {"version": "STEGO-WEB-02.1", "split": split, "cases": cases}
    return {**body, "fingerprint": digest(canon(body))}


def observation_information(split):
    """Finite empirical conditional entropies on determinate cases, in bits."""
    rows = [r for r in bank(split) if r["expected"] != "abstain"]
    entropies = {}
    for mask in range(1 << len(VIEWS)):
        selected = [v for i,v in enumerate(VIEWS) if mask & (1 << i)]
        cells = defaultdict(Counter)
        for row in rows:
            cells[canon([row["observation"][v] for v in selected])][row["expected"]] += 1
        entropies[mask] = -fsum(n / len(rows) * log2(n / sum(cell.values()))
                               for cell in cells.values() for n in cell.values())
    increments = {}
    for mask,h in entropies.items():
        given = "+".join(v for i,v in enumerate(VIEWS) if mask & (1 << i)) or "empty"
        increments[given] = {v:h-entropies[mask | (1 << i)] for i,v in enumerate(VIEWS)
                             if not mask & (1 << i)}
    return increments
