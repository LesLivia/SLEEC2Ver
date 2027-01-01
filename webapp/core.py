"""Verification logic behind the web UI, with no web framework involved.

Kept apart from app.py so it can be exercised without FastAPI, and - except for
solve_module() - without maraboupy, so parsing, code generation and report building
stay testable on any machine.

The two phases are separate calls on purpose: the UI shows a parser error verbatim,
while a failure inside Marabou gets a generic message with the detail tucked away.
"""

import hashlib
import html
import json
import pickle
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from textx import metamodel_from_str

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from verifier.sleec2marabou_parser import MarabouGenerator  # noqa: E402
from webapp import ruletext, scenes  # noqa: E402

DEFAULT_GRAMMAR = ROOT / "legos_sleec" / "sleec-grammar.txt"


# What the form chooses, and all it chooses. MarabouGenerator merges what it is given
# over its own DEFAULT_CONFIG, so every other setting - the output bound, the strict
# comparison encoding, the solver's splitting options - keeps the parser's default by
# not being named here, and keeps it when the parser gains another.
SEMANTICS = ("exclusive", "independent")


def build_generator(spec_text, grammar_text=None, output_semantics="exclusive",
                    decision_threshold=0.0):
    """Parse the spec and return a MarabouGenerator for it."""
    grammar_text = grammar_text or DEFAULT_GRAMMAR.read_text(encoding="utf-8")
    model = metamodel_from_str(grammar_text).model_from_str(spec_text)
    return MarabouGenerator(model, config={
        "output_semantics": output_semantics,
        "decision_threshold": decision_threshold,
    })


def generate_module(spec_text, workdir, grammar_text=None,
                    output_semantics="exclusive", decision_threshold=0.0):
    """Phase 1: parse the spec and write the Marabou query module. No solver involved.

    Returns (generator, code, module_path). Anything raised here is a specification or
    code-generation problem, which the UI reports verbatim.
    """
    generator = build_generator(spec_text, grammar_text, output_semantics,
                                decision_threshold)
    code = generator.generate()
    module_path = Path(workdir) / "generated_verify_model.py"
    module_path.write_text(code, encoding="utf-8")
    return generator, code, module_path


SOLVE_PROCESS = Path(__file__).with_name("solve_run.py")

MARABOU_ABORTED = (
    "Marabou stopped with an internal error (InfeasibleQueryException in its parallel "
    "mode), so no rule was verified. One of the rules' queries triggers a fault inside "
    "Marabou: try again, or verify fewer rules at a time.")

# The longest one verification may take, all of its rules together. Every bundled setup
# finishes well inside it: highway, the slowest, in about 10 minutes with 32 workers.
SOLVE_TIMEOUT = 3600

MARABOU_TIMEOUT = (
    f"Marabou did not finish within {SOLVE_TIMEOUT // 60} minutes, so the run was stopped "
    "and no rule was verified. Verify fewer rules at a time.")


def solve_module(module_path, onnx_path):
    """Phase 2: run the generated module in a process of its own. Needs maraboupy and
    the ONNX file.

    Marabou's parallel mode can abort the process it runs in; run here, that would end
    the site. In its own process only that process ends, and the user is told. A run
    longer than SOLVE_TIMEOUT is stopped the same way.

    Returns check_property()'s dict: {"results", "trace", "rules", "inputs"}.
    """
    answer = Path(module_path).with_name("answer.pickle")
    try:
        run = subprocess.run([sys.executable, str(SOLVE_PROCESS), str(module_path),
                              str(onnx_path), str(answer)], stderr=subprocess.PIPE,
                             text=True, timeout=SOLVE_TIMEOUT)
    except subprocess.TimeoutExpired:
        raise RuntimeError(MARABOU_TIMEOUT)
    sys.stderr.write(run.stderr)
    if run.returncode < 0:          # killed by a signal: Marabou's abort
        raise RuntimeError(MARABOU_ABORTED)
    if run.returncode > 0:          # a Python error, shown as before
        raise RuntimeError((run.stderr.strip().splitlines() or ["no message"])[-1])
    return pickle.loads(answer.read_bytes())


# Phase 2 solved beforehand: a bundled setup may keep solve_module()'s answer beside its
# files, written by webapp/prerun.py, so choosing it does not wait for Marabou again.
PRERUN = "prerun.json"


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def save_prerun(path, code, onnx_path, outcome):
    """Keep solve_module()'s answer, with the query and the model it answers.

    Both are kept as hashes: the answer stands only for that exact query on that exact
    network, and load_prerun() checks both before it is used. JSON keeps every float
    exactly, and allow_nan makes a value it cannot hold fail here rather than be written.
    """
    record = {
        "query_sha256": _sha256(code.encode("utf-8")),
        "model_sha256": _sha256(Path(onnx_path).read_bytes()),
        "solved": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "outcome": outcome,
    }
    Path(path).write_text(json.dumps(record, indent=1, allow_nan=False) + "\n",
                          encoding="utf-8")


def load_prerun(path, code, onnx_path):
    """The stored answer, if it answers this query on this model; otherwise None.

    None means: solve as usual. That is the answer for a missing or unreadable file, and
    for one solved from another query or model - a changed specification, setting,
    parser or network - so a stored answer is never shown for a question it did not ask.
    """
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        current = (record["query_sha256"] == _sha256(code.encode("utf-8"))
                   and record["model_sha256"] == _sha256(Path(onnx_path).read_bytes()))
        if not current:
            return None
        outcome = record["outcome"]
        # JSON has no tuples and only string keys: put back what check_property()
        # returns, (verified, {variable number: value}, exit code) in the same order.
        outcome["results"] = {
            name: (verified, {int(var): value for var, value in cex.items()}, exit_code)
            for name, (verified, cex, exit_code) in outcome["results"].items()}
        return outcome
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def network_interface(onnx_path):
    """How many inputs and outputs a model has -> (inputs, outputs).

    Read with the solver's own loader, and flattened the way the generated query reads
    them, so the counts are the ones that query will index into.
    """
    from maraboupy import Marabou
    net = Marabou.read_onnx(str(onnx_path))
    return (len(net.inputVars[0][0].flatten()),
            len(net.outputVars[0][0].flatten()))


def interface_mismatch(onnx_path, generator):
    """What about this model does not match the specification, in words, or None.

    The generated query refers to the network by position - measure 0 is input 0, and so
    on - so a model with a different shape fails somewhere inside it, as an index error
    about an array. Said here instead, while the two files can still be named.
    """
    try:
        inputs, outputs = network_interface(onnx_path)
    except Exception:
        return None            # unreadable here: let the solver say why, in its own words

    def count(n, word):
        return f"{n} {word}{'' if n == 1 else 's'}"

    wrong = []
    if inputs != len(generator.measures):
        wrong.append(f"The network has {count(inputs, 'input')}, but the specification "
                     f"declares {count(len(generator.measures), 'measure')}.")
    if outputs != len(generator.outputs):
        wrong.append(f"The network has {count(outputs, 'output')}, but the "
                     f"specification declares "
                     f"{count(len(generator.outputs), 'output event')}.")
    if not wrong:
        return None
    wrong.append("A model's inputs must be the measures, in declaration order, and its "
                 "outputs the output events.")
    return " ".join(wrong)


def _show(value, kind):
    """A boolean measure takes only 0 or 1, so it reads better as True or False.

    Anything else is shown as the number it is - including a boolean that somehow came
    back between the two, which is worth seeing rather than rounding away.

    Ten significant digits, not four. A strict comparison is encoded by moving the bound
    just inside the threshold, by as little as 1e-6, so at four digits a value sitting
    inside the bound prints as the threshold itself: 1.999999 reads as 2. That hides the
    difference between a counter-example that proves something and one that only touches
    the boundary, where the rule never applied.
    """
    if kind == "boolean":
        if abs(value) <= 1e-6:
            return "False"
        if abs(value - 1.0) <= 1e-6:
            return "True"
    return f"{value:.10g}"


def label_counterexample(cex, measures, outputs, used_names, kinds):
    """Marabou reports {variable number: value}; attach names where the count matches.

    _record_result() in the parser collects input variables first, then outputs, and a
    dict comprehension keeps that insertion order, so zipping against declaration order
    labels them. The parser's language rule is that measures are the network inputs in
    declaration order and output events its outputs, so the orders agree. A variable
    missing from the assignment changes the count: then the raw variable numbers are
    shown rather than a guess that could mislabel every value.

    'used_names' are the inputs the sub-rule's condition compares, from the generated
    module. Those rows are flagged related, and so is every output: the verdict turns on
    which output wins, so the outputs are always part of reading the result.

    'kinds' is the generator's measure_kinds, which says which measures are booleans.

    'output' says which side of the network a row belongs to, so the report can show what
    it reads apart from what it answers. Without names there is no telling the two apart,
    so it is None there rather than a guess.
    """
    names = ([n for n, _ in sorted(measures.items(), key=lambda kv: kv[1])]
             + [n for n, _ in sorted(outputs.items(), key=lambda kv: kv[1])])
    items = list(cex.items())
    if len(items) != len(names):
        return [{"name": f"variable {v}", "var": v, "value": f"{val:.4g}",
                 "raw": float(val), "related": True, "output": None}
                for v, val in items]

    related = set(used_names) | set(outputs)
    # 'raw' is the number a scene renderer draws from; 'value' is what the table shows.
    return [{"name": n, "var": v, "value": _show(val, kinds.get(n)), "raw": float(val),
             "related": n in related, "output": n in outputs}
            for n, (v, val) in zip(names, items)]


# The words the grammar reserves, as it lists them. A rule can only hold some of these,
# but marking by the language's own list is what keeps the two in step.
KEYWORDS = ("and", "boolean", "causation", "constant", "days", "else", "equal", "event",
            "eventually", "exists", "false", "for", "forbid", "happenBefore", "hours",
            "iff", "imply", "includes", "invariant", "meanwhile", "measure", "minutes",
            "mutualExclusive", "not", "numeric", "opposite", "or", "otherwise", "scale",
            "seconds", "then", "true", "unless", "until", "when", "while", "within",
            "witness")


def highlight_rule(text, measures, outputs, constants=()):
    """The rule as written, with its keywords, what it reads, demands and compares.

    A measure is read in braces, so {v1X} is marked whole; an output event and a constant
    are bare words and are marked wherever they stand alone. Everything is escaped first,
    so the rule's own text can never introduce markup - and the keywords are marked before
    anything else, while the text is still only text.
    """
    marked = html.escape(text or "")
    marked = re.sub(r"\b(" + "|".join(KEYWORDS) + r")\b",
                    r'<b class="kw">\1</b>', marked)
    for names, cls in ((measures, "measure"), (outputs, "output"),
                       (constants, "constant")):
        if not names:
            continue
        pattern = "|".join(map(re.escape, sorted(names, key=len, reverse=True)))
        # These passes read text the keyword pass has already marked up, so a name that
        # happened to be 'b', 'kw' or 'class' could otherwise be matched inside a tag:
        # reaching '>' without crossing '<' means the match is inside one.
        outside_tags = r"(?![^<]*>)"
        if cls == "measure":
            marked = re.sub(r"\{(" + pattern + r")\}" + outside_tags,
                            r'<b class="measure">{\1}</b>', marked)
        else:
            marked = re.sub(r"\b(" + pattern + r")\b" + outside_tags,
                            rf'<b class="{cls}">\1</b>', marked)
    return marked


def rule_sections(name, text, defeaters, subrules):
    """A rule as written -> its sections, and the sub-rule that checked each one.

    The sections follow the normalization: the main case, then one per 'unless' that has
    a sub-rule, flat or in braces. The parser numbers every 'unless' in text order, so the
    i-th one in the text is checked by '<r>_unless<i>'. A bare 'unless' has no sub-rule,
    so its text stays in the section before it. The main case is checked by '<r>_main', or
    by '<r>' itself when the rule has no defeater. Cutting the text rather than the tree
    keeps the sections aligned with what the reader sees, character for character.

    If the text and the tree disagree on how many defeaters there are, the rule stays in
    one section that no sub-rule claims: a rule coloured by the wrong check would read
    worse than one not coloured.

    One answer, used twice: to colour the rule as written by each section's verdict, and
    to show a sub-rule which part of that rule it is.
    """
    main = (f"{name}_main" if f"{name}_main" in subrules
            else name if name in subrules else None)
    found = [match.start() for match in re.finditer(r"\bunless\b", text)]
    if len(found) != defeaters:
        return [text], [None]
    starts, owners = [0], [main]
    for i, start in enumerate(found, start=1):
        if f"{name}_unless{i}" in subrules:
            starts.append(start)
            owners.append(f"{name}_unless{i}")
    return [text[a:b].strip() for a, b in zip(starts, starts[1:] + [len(text)])], owners


def chosen_output(rows, semantics="exclusive", threshold=0.0):
    """The output event the network picked on this assignment: its largest output.

    The argmax head takes exactly one action, and the report names it in the
    specification's own words - the names its rules use - rather than in those of
    whatever environment the model was trained in. Under "independent" the largest
    output is taken only above the decision threshold; below it the network takes
    no action, and there is none to name.
    """
    outputs = [row for row in rows if row.get("output")]
    if not outputs:
        return None
    top = max(outputs, key=lambda row: row["raw"])
    if semantics == "independent" and top["raw"] <= threshold:
        return None
    return top["name"]


def decision_margin(rows, occs, semantics="exclusive", threshold=0.0):
    """How far the winner is above the best output the rule allows, with both names.

    'then A' allows A and 'then A else B' either one; 'then not A' allows every other
    output. Under "independent" an action must also clear the decision threshold, so the
    threshold stands among the outputs: it wins when none of them reaches it.
    """
    scores = {row["name"]: row["raw"] for row in rows if row.get("output")}
    if not scores:
        return None
    if semantics == "independent":  # first, so an output equal to it does not win
        scores = {"the decision threshold": threshold, **scores}
    named = [occ.event.event.name for occ in occs]
    allowed = [n for n in scores if n not in named] if occs[0].neg else named
    winner = max(scores, key=scores.get)
    best = max(allowed, key=scores.get)
    return {"value": f"{scores[winner] - scores[best]:.4f}", "winner": winner, "over": best}


def scene_renderer(generator):
    """The scene renderer for this specification's interface, or None if we know none."""
    return scenes.pick_renderer(generator.measures, generator.outputs)


def build_report(outcome, generator):
    """Shape check_property()'s dict into one panel per original rule, in spec order.

    Nothing is recomputed: the grouping, the rule text and the per-rule verdict all come
    from the generated module. Only presentation is derived here - the per-sub-rule label,
    the names of the counter-example variables and the drawing of the scene.
    """
    results = outcome["results"]
    renderer = scene_renderer(generator)
    # The sub-rules exist only as trees; printing them back gives the report something
    # to show beside the rule as written.
    normalized = {n.name: n for n in generator.normalize_rules()}
    # How many defeaters each rule was written with, in braces or not, so the sections cut
    # out of its text can be checked against the tree before they are coloured by a verdict.
    defeaters = {rule.name: len(generator._unless_chain(rule.response.defeater))
                 for rule in generator.model.ruleBlock.rules}

    def marked(text):
        """Rule text with what it reads, what it demands and what it compares marked."""
        return highlight_rule(text, generator.measures, generator.outputs,
                              generator.constants)

    def constants_of(text):
        """The constants that text names, with their values."""
        return ruletext.constants_used(text, generator.constants)

    groups = []
    for name, info in outcome["rules"].items():
        text = ruletext.without_comments(info["text"] or "").strip()
        # The panel already carries the rule's name, so the text starts at 'when'.
        if text.startswith(name):
            text = text[len(name):].lstrip()
        # The rule as written, cut where each sub-rule starts, and which one checked each cut.
        # A sub-rule is shown as its own part of this text rather than as the normalized
        # form it was verified in: the rule is what the reader knows.
        sections, owners = rule_sections(name, text, defeaters.get(name, 0),
                                         set(info["subrules"]))
        marks = [marked(section) for section in sections]
        constants = constants_of(text)

        parts = []
        for sub in info["subrules"]:
            verified, cex, exit_code = results[sub]
            if verified:
                status = "COMPLIANT"
            elif exit_code == "sat":
                status = "VIOLATED"
            else:
                # Neither proved nor broken: the solver stopped without deciding. Its own
                # word for it lives in exit_code, which the report does not show.
                status = "UNVERIFIED"
            # The inputs this sub-rule's condition compares; the rest of the 25 were only
            # bounded by their declared ranges and say nothing about why the rule failed.
            used = [field["name"] for field in outcome["inputs"][sub]]
            violated = status == "VIOLATED"
            rows = (label_counterexample(cex, generator.measures, generator.outputs,
                                         used, generator.measure_kinds)
                    if violated else [])
            # What the rule demanded here, in its own words: 'outputSlower', or
            # 'not outputSlower' where the rule forbids rather than requires, or
            # 'outputHalt else outputSlow' where it chains the actions it accepts.
            # 'allowed' is the same thing as names: a violation is the network taking
            # none of them, so every one of them is what the reader is pointed at.
            occs = normalized[sub].occs if sub in normalized else []
            expected = ruletext.response_text(occs) if occs else None
            allowed = [occ.event.event.name for occ in occs]
            # What the model did instead, named as the specification names it.
            action = (chosen_output(rows, generator.config["output_semantics"],
                                    generator.config["decision_threshold"])
                      if violated else None)
            # The measures this part of the rule names itself. Narrower than 'used': a
            # normalized sub-rule also carries the conditions it was given to rule the
            # other alternatives out, so it compares inputs its own text never mentions.
            own_text = " ".join(text for text, owner in zip(sections, owners)
                                if owner == sub)
            names_here = set(ruletext.names_used(own_text, generator.measures))
            # Which rows the reader is being pointed at: the measures this part names,
            # every action it would have accepted, and the one the network took instead.
            # The last wins where a rule forbids an output and the network produced it,
            # so the same row is both demanded against and taken.
            for row in rows:
                if row["output"]:
                    row["role"] = ("got" if row["name"] == action
                                   else "wanted" if row["name"] in allowed else None)
                else:
                    row["role"] = "used" if row["name"] in names_here else None
            parts.append({
                "name": sub,
                "status": status,
                "text": text,
                # The rule as written, with this sub-rule's own part of it coloured and
                # the rest left plain: which part of the rule this check was about.
                # Inside a sub-rule's own diagnosis there is nothing left to open, so no
                # section carries an owner to open it with.
                "sections": [{"html": mark, "owner": None,
                              "status": status if owner == sub else None}
                             for mark, owner in zip(marks, owners)],
                "constants": constants,
                "expected": expected,
                # The actions accepted, so the report can say whether it is naming one
                # demanded response or a chain of alternatives.
                "allowed": allowed,
                "related_rows": [row for row in rows if row["related"]],
                "all_rows": rows,
                "action": action,
                "margin": (decision_margin(rows, occs, generator.config["output_semantics"],
                                           generator.config["decision_threshold"])
                           if violated and occs else None),
                # A violation with no action: no output cleared the decision threshold.
                "no_action": violated and action is None,
                "threshold": generator.config["decision_threshold"],
                # Only a violation has an assignment to draw. scenes.render() refuses
                # empty rows anyway; this says so where the decision is made. The
                # constants go with the rows: a renderer reads the environment's shape
                # off the ranges the specification declares, not off a guess of its own.
                "scene": (scenes.render(renderer, rows, generator.constants)
                          if violated else None),
            })
        groups.append({
            "name": name,
            "text": text,
            # The text cut into one section per sub-rule: each marked up, carrying the
            # verdict of the check that covered it and the name of that check - which is
            # what the report opens the section's own diagnosis by. A section no check
            # covered carries neither.
            "sections": [{"html": mark,
                          "status": {p["name"]: p["status"] for p in parts}.get(owner),
                          "owner": owner if owner in {p["name"] for p in parts}
                          else None}
                         for mark, owner in zip(marks, owners)],
            "constants": constants,
            "verdict": info["verdict"],
            "parts": parts,
        })
    return groups
