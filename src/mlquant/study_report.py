"""A self-contained, network-free view of recorded research scenarios."""

import json


def render(report):
    return _PAGE.replace("__DATA__", json.dumps(report, allow_nan=False).replace("<", "\\u003c"))


_PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Portfolio accounting lab · MLQuant</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1040px;padding:32px 5vw;background:#f3f5f1;color:#142d35;font:16px/1.55 system-ui}
nav,.row{display:flex;align-items:center;gap:12px;flex-wrap:wrap;justify-content:space-between}
a,small{color:#006758;font-weight:650}nav,small{letter-spacing:.07em;text-transform:uppercase;font-size:13px}
h1{font:normal clamp(36px,5vw,62px)/1.06 Georgia;margin:32px 0 14px;letter-spacing:-.035em}
h2,p{margin:8px 0 16px}h2{font-size:21px}section,details{padding:clamp(14px,3vw,28px);border:1px solid #d5dfdb;background:white;border-radius:14px;margin:20px 0}
select,button{font:inherit;background:white;border:1px solid #b8cbc5;border-radius:7px;padding:7px;color:#163d42;cursor:pointer}
strong{font-size:30px;font-variant-numeric:tabular-nums}svg{width:100%;height:auto;display:block}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;text-align:right}
th,td{padding:8px;border-bottom:1px solid #dde7e0;white-space:nowrap}th:first-child,td:first-child{text-align:left}
.scroll{overflow:auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px}
summary{cursor:pointer;font-weight:650}footer,.hint{font-size:14px;color:#51676d}output{display:block}
</style>
<nav><span>MLQuant / <span id="source"></span></span><a href="https://github.com/initial-d/ml-quant-trading">Source on GitHub ↗</a></nav>
<main><h1>How much does rebalancing cost?</h1>
<p id="intro"></p>
<section><div class="row"><label>Accounting <select id="mode"><option value="constrained">Constrained fills</option><option value="drift">Self-financing</option><option value="target">Target changes</option></select></label>
<label>One-way fee <select id="rate"></select></label></div>
<p id="explain" class="hint"></p>
<small>Final wealth per $1</small><output aria-live="polite"><strong id="wealth"></strong> <span id="delta"></span></output>
<svg viewBox="0 0 740 212" role="img" aria-label="Wealth over time. Dashed line shows the same accounting at zero cost.">
<path d="M10 12H730M10 105H730M10 198H730" stroke="#dee8e6"/>
<polyline id="reference" stroke="#9b6949" stroke-width="3" stroke-dasharray="6 5" fill="none"/>
<polyline id="curve" stroke="#007663" stroke-width="3" fill="none"/></svg>
<div class="row hint"><span id="start"></span><span>Dashed · zero fee</span><span id="end"></span></div>
<p id="range" class="hint"></p></section>
<section><small>Signal diagnostics</small><h2>Which associations survive correction?</h2>
<p class="hint">Full sample · one-row forward returns · Newey–West inference · Benjamini–Yekutieli across both metrics and all selected factors. Missing estimates appear as dashes.</p>
<div class="scroll"><table><thead><tr><th>Factor</th><th>Metric</th><th>Dates</th><th>Mean</th><th>p</th><th>Adjusted p</th></tr></thead><tbody id="stats"></tbody></table></div></section>
<section><small>Audit</small><h2>Timing and execution</h2><p id="audit"></p><p id="folds"></p><ul id="limits"></ul></section>
<details><summary>Reproduce this run</summary><pre id="cmd"></pre><button id="download">Download run JSON</button><pre id="meta"></pre></details>
</main><footer>Research only · No live data or orders · <a href="https://initial-d.github.io/ml-quant-trading/">MLQuant project</a></footer>
<script>
const data=__DATA__;
const el=id=>document.getElementById(id), put=(id,text)=>el(id).textContent=text;
put('source',data.source.category);
put('intro',data.portfolio+' · '+data.assets+' assets · '+data.dates+' panel dates. '+data.factor_policy+'. '+(data.training?'Only out-of-sample dates appear in the chart. ':'')+'Research diagnostics only. No investment inference.');
data.scenarios.forEach((r,i)=>el('rate').add(new Option(r.bps+' bps',i,false,r.bps===data.costs_bps)));
function draw(){
 const r=data.scenarios[el('rate').value], m=el('mode').value, x=r[m], base=data.scenarios[0][m];
 put('explain',{target:'Charge changes in target weights, including entry. Ignore weight drift.',drift:'Mark existing holdings before rebalancing. Pay fees from cash and assume full fills.',constrained:'Apply directional permissions and cash limits. Blocked sales cannot fund purchases.'}[m]);
 const last=a=>a[a.length-1];
 put('wealth','$'+last(x).toFixed(4));put('delta',(last(x)-last(base)).toFixed(4)+' vs zero fee');
 let lo=1,hi=1;
 for(const s of data.scenarios)for(const v of s[m]){lo=Math.min(lo,v);hi=Math.max(hi,v)}
 const line=a=>a.map((v,i)=>[10+720*i/Math.max(a.length-1,1),198-186*(v-lo)/(hi-lo||1)].join(',')).join(' ');
 el('curve').setAttribute('points',line(x));el('reference').setAttribute('points',line(base));
 put('start',data.timeline[0]);put('end',last(data.timeline));
 put('range','Chart scale $'+lo.toFixed(3)+' – $'+hi.toFixed(3)+(m==='constrained'?' · Fees paid $'+r.fees.toFixed(4)+' · Unfilled notional $'+r.unfilled.toFixed(4):''));
}
el('mode').onchange=el('rate').onchange=draw;draw();
for(const row of data.statistics){
 const tr=el('stats').insertRow();
 for(const v of [row.factor,row.metric,String(row.dates),row.mean,row.p,row.q_by])
 tr.insertCell().textContent=v==null?'—':typeof v==='number'?v.toPrecision(4):v;
}
const c=data.checks;
put('audit',c.missing_cells+' missing cells · '+c.zero_volume_observations+' zero-volume observations · '+c.mask_order.value_changes+' changed factor values under output-only masking. '+c.by_significant+' of '+c.tests+' tests pass adjusted p < 0.05, compared with '+c.raw_significant+' before correction.');
put('folds',(c.prefix_checks.length?'':'No comparable prefix tested. ')+c.prefix_checks.map(r=>'Rows before '+r.stop+' · '+r.compared+' compared, '+r.value_changes+' value changes, '+r.mask_changes+' mask changes.').join(' ')+' '+(data.training?data.training.folds.length+' purged training folds.':'No training split tested.'));
for(const note of data.limitations){const li=document.createElement('li');li.textContent=note;el('limits').append(li)}
put('cmd',data.command);put('meta',JSON.stringify({source:data.source,environment:data.environment,options:data.options,screening:data.screening,checks:c},null,2));
el('download').onclick=()=>{const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'}));a.download='report.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
</script></html>"""
