"""Blind human A/B realism study: a static HTML page that shows the original simulation and the Cosmos version of
each clip side by side in random order and asks "which one looks like real underwater footage?".

The randomisation key is written to a separate file so raters cannot see it. Votes are kept in the browser and
exported as JSON; analyse with a one-sided binomial test (H1: raters pick the Cosmos clip more than 50% of the time).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Underwater footage study</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1800px;margin:2em auto;padding:0 1em}}
.pair{{display:flex;gap:1em}}video{{width:100%}}.opt{{flex:1}}button{{font-size:1.1em;margin:.5em 0}}</style></head>
<body><h1>Which clip looks like real underwater footage?</h1>
<p>For each pair choose the clip that looks more like footage from a real underwater camera. There is no right answer
for any single pair. Progress is saved in this browser; press "Export" at the end and send the file back.</p>
<div id="q"></div><button onclick="exportVotes()">Export</button>
<script>
const pairs = {pairs};
let votes = JSON.parse(localStorage.getItem('s2r_votes') || '{{}}');
function render(){{
  const q = document.getElementById('q'); q.innerHTML = '';
  pairs.forEach(p => {{
    const d = document.createElement('div');
    d.innerHTML = `<h3>Pair ${{p.id}}</h3><div class="pair">` + ['A','B'].map(k =>
      `<div class="opt"><video src="${{p[k]}}" controls loop muted playsinline></video>
       <button onclick="vote('${{p.id}}','${{k}}')">${{votes[p.id]===k?'Selected: ':''}}Clip ${{k}} looks real</button></div>`).join('') + '</div>';
    q.appendChild(d);
  }});
}}
function vote(id,k){{ votes[id]=k; localStorage.setItem('s2r_votes', JSON.stringify(votes)); render(); }}
function exportVotes(){{ const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob([JSON.stringify(votes)],{{type:'application/json'}})); a.download='votes.json'; a.click(); }}
render();
</script></body></html>"""


def build(exp_dir: Path, seed: int = 7) -> Path:
    rng = random.Random(seed)
    pairs, key = [], {}
    i = 0
    for clip in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
        for enh in sorted(clip.glob("cosmos_enhanced_*.mp4")):
            i += 1
            a, b = f"{clip.name}/cosmos_input_vision.mp4", f"{clip.name}/{enh.name}"
            flip = rng.random() < 0.5
            pairs.append({"id": str(i), "A": b if flip else a, "B": a if flip else b})
            key[str(i)] = {"clip": clip.name, "variant": enh.stem[len("cosmos_enhanced_"):],
                           "cosmos_is": "A" if flip else "B"}
    rng.shuffle(pairs)
    out = exp_dir / "blind_study.html"
    out.write_text(PAGE.format(pairs=json.dumps(pairs)))
    (exp_dir / "blind_study_key.json").write_text(json.dumps(key, indent=1))
    return out


def analyse(votes: list[dict], key: dict) -> dict:
    """votes: list of {pair_id: 'A'|'B'} dicts, one per rater."""
    from scipy.stats import binomtest
    k = n = 0
    for v in votes:
        for pid, choice in v.items():
            n += 1
            k += choice == key[pid]["cosmos_is"]
    return {"n": n, "cosmos_chosen": k, "p_one_sided": binomtest(k, n, 0.5, alternative="greater").pvalue if n else None}
