
"use strict";

const main = document.querySelector("#main");
const evidence = "/results/review/";
const validation = "/results/phase2_final_validation/";
const figures = "/paper/final/figures/";
const f = (n, d = 3) => Number(n).toFixed(d);
const pct = (n, d = 2) => f(n * 100, d) + "%";
const avg = (rows, get) => rows.reduce((sum, row) => sum + get(row), 0) / rows.length;
const safe = text => String(text).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const href = (path, label) => '<a href="' + safe(path) + '">' + safe(label) + '</a>';
const source = (path, label) => '<p class="source">Evidence · ' + href(path, label) + '</p>';
const table = (head, rows, groups = null) => '<div class="table-wrap" tabindex="0"><table>' +
  (groups ? groups.map(([,n]) => '<colgroup span="' + n + '"></colgroup>').join("") : "") +
  '<thead>' + (groups ? '<tr class="band">' + groups.map(([label,n]) =>
    '<th scope="colgroup" colspan="' + n + '">' + label + '</th>').join("") + '</tr>' : "") + '<tr>' +
  head.map(x => '<th scope="col">' + x + '</th>').join("") + '</tr></thead><tbody>' +
  rows.map(([first,...rest]) => '<tr><th scope="row">' + first + '</th>' +
    rest.map(x => '<td>' + x + '</td>').join("") + '</tr>').join("") + '</tbody></table></div>';
const exhibit = (name, alt, label, layout = "") => '<figure' + (layout ? ' class="' + layout + '"' : '') +
  '><img src="' + figures + name + '.svg" alt="' + safe(alt) + '"><figcaption>' + safe(label) + '</figcaption></figure>';
const header = (tag, title, text, exploratory = false) =>
  '<div class="eyebrow' + (exploratory ? ' exploratory' : '') + '">' + tag + '</div><h1>' + title +
  '</h1><p class="lede">' + text + '</p>';

let data;
let live = false;
const official = () => data.runs.filter(r => r.test);
const name = v => data.names[v] || v;

function overview() {
  const training = official();
  const standard = training.filter(r => r.variant === "mtp");
  const v1 = training.filter(r => r.variant === "ga_mtp");
  const gap = avg(v1, r => r.validation.perplexity) - avg(standard, r => r.validation.perplexity);
  return header("Official study / P2-005 and P2-008", "Does gradient alignment help multi-token prediction?",
    "Three matched seed blocks test whether an adaptive auxiliary weight improves next-token prediction in DistilGPT2.") +
    '<section class="finding"><div class="large">+' + f(gap, 3) +
    '</div><div><div class="label">Validation perplexity points · V1 minus Standard</div>' +
    '<p>Standard MTP led GA-MTP V1 in every matched validation and held-out seed pair.</p></div></section>' +
    '<h2>Three-model comparison</h2><p class="caption">Frozen epoch 30 · means over seeds 417–419. Head 1 CE in nats per token. Lower PPL is better.</p>' +
    table(["Model","CE","PPL","Top-1","CE","PPL","Top-1","Active min","Peak GiB"],
      ["ntp","mtp","ga_mtp"].map(v => {
        const rows = training.filter(r => r.variant === v);
        const metrics = split => [f(avg(rows,r=>r[split].cross_entropy),3),f(avg(rows,r=>r[split].perplexity),2),
          pct(avg(rows,r=>r[split].top1_accuracy))];
        return [name(v), ...metrics("validation"), ...metrics("test"), f(avg(rows,r=>r.validation.training_seconds)/60,1),
          f(avg(rows,r=>r.validation.peak_allocated_gib),2)];
      }), [["",1],["Validation",3],["Held-out test",3],["Training resources",2]]) +
    '<div class="columns"><article><h3>The two ablations</h3><p>The magnitude cap never bound. Small positive cosines kept the direction-gated weight low.</p>' +
    href("#controller","Inspect the controller") + '</article><article><h3>Calibrated follow-up</h3><p>V2 reduced the V1 gap in a development seed. Confirmation remains deferred.</p>' +
    href("#calibration","Read the exploratory results") + '</article></div>';
}

function architecture() {
  return header("Method", "One causal trunk, two horizons",
      "All variants predict the next token from the same causal representation. The MTP variants add a horizon-two projection and share the vocabulary weights.") +
    '<div class="columns">' +
    exhibit("architecture","Shared causal trunk feeds two horizons with tied vocabulary weights","NTP uses the upper branch. MTP also uses the lower branch.") +
    exhibit("gradient-flow","Separate hidden gradient probes drive a detached combined loss","The controller affects training through the detached coefficient.") +
    '</div><div class="equations"><article><h3>Masked cross-entropy</h3><pre>hₜ = fθ(x≤t)\nz₁ = Whₜ      z₂ = WAhₜ\nLᵢ = mean CE(zᵢ, xₜ₊ᵢ) over valid spans</pre><p>Windows use a length mask. Genuine end-of-sequence tokens remain valid.</p></article>' +
    '<article><h3>Auxiliary coefficient</h3><pre>L = L₁ + stopgrad(λ)L₂\nNTP         λ = 0\nStandard    λ = 0.5\nV1          λ = 0.5 max(0, c) M\nV2          λ = 0.5 clip(c/0.05, 0, 1) M</pre>' +
    '<p>c is the cosine of the hidden gradients. M is min(1, ‖g₁‖/(0.5‖g₂‖ + ε)).</p></article></div>';
}

function runs() {
  return header("Run register", "Experiment explorer", "Inspect all 31 completed Phase 2 training runs. The 15 official test results are attached only to their frozen checkpoints.") +
    '<div class="controls"><label>Cohort<select id="cohort"><option value="">All cohorts</option>' +
    [...new Set(data.runs.map(r=>r.cohort))].map(c=>'<option>'+c+'</option>').join("") +
    '</select></label><label>Seed<select id="seed"><option value="">All seeds</option>' +
    [...new Set(data.runs.map(r=>r.seed))].sort().map(s=>'<option>'+s+'</option>').join("") +
    '</select></label><label>Model<select id="variant"><option value="">All models</option>' +
    [...new Set(data.runs.map(r=>name(r.variant)))].sort().map(v=>'<option>'+safe(v)+'</option>').join("") +
    '</select></label></div><div id="run-table"></div>';
}

function renderRuns() {
  const filters = ["cohort","seed","variant"].map(id=>document.querySelector("#"+id).value);
  const subset = data.runs.filter(r=>
    [r.cohort,String(r.seed),name(r.variant)].every((v,i)=>!filters[i] || v===filters[i]));
  document.querySelector("#run-table").innerHTML = '<p class="count" role="status">' + subset.length +
    ' run' + (subset.length === 1 ? '' : 's') + '</p>' + table(
    ["Cohort","Evidence scope","Seed","Model","Epoch","Clip","Val PPL","Val top-1","Test PPL","Receipt"],
    subset.map(r=>[r.cohort,r.test?"Official":"Development",r.seed,name(r.variant),r.epoch,r.clip ?? "1",
      f(r.validation.perplexity),pct(r.validation.top1_accuracy),r.test?f(r.test.perplexity):"—",
      href("/"+r.source,"Source")]));
}

function learning() {
  return header("Official validation / P2-005", "Learning curves", "Head 1 loss on the training batches falls beyond each run’s best validation epoch. The registered comparison uses epoch 30.") +
    exhibit("training-dynamics","Head 1 training CE falls while validation PPL rises late",
      "Headline models. Lines show seed means and shading shows one sample standard deviation.") +
    exhibit("validation-trajectories","Validation PPL rises after early minima in all five configurations",
      "All five arms. Validation PPL by epoch with one sample standard deviation over seeds.","single") +
    exhibit("matched-endpoints","Seed markers compare the terminal validation and held-out results",
      "Final validation and test use the same perplexity scale. Each marker is one matched seed.") +
    source(validation+"per_epoch.csv","450 epoch observations");
}

function controller() {
  const v1 = data.controllers.filter(r=>r.variant==="ga_mtp");
  return header("Official ablations / P2-005", "Auxiliary gradient suppression",
    "The direction gate passed almost all steps but usually passed a small coefficient. The magnitude cap recorded zero bindings in all six equipped runs.") +
    exhibit("controller","Mean coefficient and hidden cosine over epochs","Standard MTP’s fixed λ and the cap-only λ both equal 0.5.") +
    table(["Seed","Mean cosine","Mean λ","Zero-weight updates","Binding / eligible"],
      v1.map(r=>[r.seed,f(r.gradient_cosine_mean,5),f(r.dynamic_lambda_mean,5),r.zero_lambda_count,
        r.magnitude_cap_activation_count+" / "+r.magnitude_cap_activation_denominator])) +
    source(validation+"controller_by_run.csv","Run-level gradient probes");
}

function test() {
  return header("Official held-out test / P2-008", "Held-out evaluation",
    "Head 1 was evaluated once per frozen epoch-30 checkpoint. Every run used the same 281,242 valid test targets.") +
    table(["Model","Seed","CE (nats)","Perplexity","Top-1","Correct","Receipt"],
      official().map(r=>[name(r.variant),r.seed,f(r.test.cross_entropy,4),f(r.test.perplexity),
      pct(r.test.top1_accuracy,3),r.test.correct,href("/"+r.source,"Source")])) +
    source(evidence+"held-out/held_out_report.json","Registration-linked held-out report");
}

function calibration() {
  const clip = data.clipping_audit;
  return header("Development validation / P2-007B, P2-007D, P2-010 and P2-011B", "Calibrated V2",
    "V2 increases the coefficient for weak positive alignment. At seed 502 and epoch 30, V2 closed most of the V1 validation gap while Standard retained the lower perplexity.",true) +
    exhibit("calibration","Validation trajectories for the pilot and long-horizon development cohorts",
      "Single-seed development comparisons. The short pilot and long-horizon runs have different seeds.") +
    table(["Cohort","Seed","Epoch","Model","Val PPL","Val top-1"],data.runs.filter(r=>["P2-007B","P2-007D","P2-010"].includes(r.cohort))
      .map(r=>[r.cohort,r.seed,r.epoch,name(r.variant),f(r.validation.perplexity),pct(r.validation.top1_accuracy,4)])) +
    '<h2>Global clipping threshold</h2><p>The paired NTP mean reduction was '+f(clip.mean_ce_reduction,6)+
    ' nats and mean top-1 gain was '+f(clip.mean_accuracy_gain_percentage_points,4)+
    ' percentage points. Both missed the practical gates. The retained threshold is 1.0.</p>' +
    source(evidence+"clipping-audit/independent_acceptance.json","Clipping acceptance audit") +
    '<h2>Confirmation deferred</h2><p>The prospective three-seed study awaits a certified independent corpus and execution authorization.</p>' +
    source(evidence+"confirmation/confirmation_registration.json","Frozen confirmation registration");
}

function cache() {
  const longPrompt = data.cache.by_length["512"].paired_speedup_across_workloads.median;
  return header("Archived benchmark / P2-009-R1", "Key–value cache",
    "Pretrained DistilGPT2 on one Tesla T4 with FP32 SDPA and TF32 disabled. The benchmark compares identical prompts and greedy decoding settings.") +
    '<div class="finding"><div class="large">'+f(data.cache.median)+'×</div><div><div class="label">Median paired speedup · 32 primary workloads</div>'+
    '<p class="evidence-note"><strong>'+f(longPrompt)+'×</strong> at 512 prompt tokens. <strong>'+data.cache.exact_pairs+
    '/'+data.cache.exact_pairs+'</strong> exact token pairs across 41 registered workloads.</p></div></div>' +
    exhibit("kv-cache","Cached wall latency stays approximately flat and paired speedup increases with prompt length",
      "Eight primary workloads per prompt length. Segments span workload-level speedup ranges.","compact") +
    table(["Prompt tokens","Off / on (ms)","Off / on (tok/s)","Off / on (MiB)","Speedup"],
      Object.entries(data.cache.by_length).map(([n,s])=>[n,
        ...[["end_to_end_wall_ms",1],["tokens_per_second",1],["peak_allocated_bytes",1048576]].map(([k,d])=>
          ["uncached","cached"].map(mode=>f(s.modes[mode][k].median/d,1)).join(" / ")),
        f(s.paired_speedup_across_workloads.median)+"×"])) +
    '<details><summary>Inspect individual workloads</summary>' +
    table(["Grid","Prompt","Input tokens","New tokens","Off (ms)","On (ms)","Paired speedup"],
      data.cache.cases.map(r=>[safe(r.family),safe(r.prompt),r.prompt_tokens,r.new_tokens,
        f(r.modes.uncached.end_to_end_wall_ms,1),f(r.modes.cached.end_to_end_wall_ms,1),f(r.speedup)+"×"])) +
    '</details><p>The historical FP16 run matched '+data.fp16.exact_pairs+' of '+data.fp16.pairs+
    ' token pairs. The failed cases diverged at the second generated token near a tied argmax.</p>' +
    source(evidence+"cache/benchmark.json","Paired timing and token observations") +
    source(evidence+"cache/science_diagnostics.json","First-divergence logit diagnostic");
}

function demo() {
  const archive = data.archived_demo;
  const mode = live ? "Live CPU inference available" : "Offline evidence mode";
  const archivePane = '<section id="demo-fallback"><h2>Archived CPU rehearsal</h2>'+
    '<p class="caption">Recorded results from verified project checkpoints. The archival view runs without model files.</p>'+
    '<details id="archived-rehearsal"><summary>Show archived outputs from all three models</summary>'+
    '<div id="archived-output" aria-live="polite"></div><p>'+
    href("/review/receipts/cpu-demo.json","Rehearsal receipt")+'</p></details>'+
    source(evidence+"cpu/project_checkpoint_demo.json","Earlier seed-417 NTP token check ("+archive.prompt_tokens+" prompt tokens)")+'</section>';
  const form = '<form id="generate"><label>Prompt<textarea id="prompt" required maxlength="4000">The results of the experiment showed that</textarea></label>'+
    '<div class="controls"><label>Verified checkpoint<select id="model"><option value="ntp">Base NTP</option>'+
    '<option value="mtp">Standard MTP</option><option value="ga_mtp">GA-MTP V1</option></select></label>'+
    '<label>New tokens<input id="tokens" type="number" value="8" min="1" max="64" required></label>'+
    '<button type="submit">Run both modes</button></div></form><div id="generation-result" aria-live="polite"></div>';
  return header(mode, "Project checkpoint demonstration",
    live ? "Generate with a verified seed-417 checkpoint in both cache modes. Each time measures CPU generation after warmup."
         : "The dashboard is running from local evidence. Start the server in live mode to generate on verified CPU checkpoints.") +
    (live ? form : '') + archivePane;
}

async function showRehearsal(event) {
  if (!event.currentTarget.open) return;
  const target = event.currentTarget.querySelector("#archived-output");
  if (target.dataset.loaded) return;
  target.textContent = "Loading the local rehearsal receipt…";
  try {
    const response = await fetch("/review/receipts/cpu-demo.json");
    if (!response.ok) throw new Error("Archived receipt could not be loaded.");
    const rows = await response.json();
    target.innerHTML = '<p class="caption">Archived CPU measurements from the rehearsal. Prompt: '+
      safe(rows[0].prompt)+'</p><div class="archived-runs">' + rows.map(row =>
      '<article><h3>'+safe(name(row.variant))+'</h3><pre>'+safe(row.cached.text)+'</pre>'+
      '<p>'+ (row.exact ? 'Exact token match' : 'Token divergence') +
      ' · uncached '+f(row.uncached.milliseconds,1)+' ms · cached '+f(row.cached.milliseconds,1)+' ms</p>'+
      '<pre>'+row.cached.token_ids.join(" ")+'</pre></article>').join("")+'</div>';
    target.dataset.loaded = "true";
  } catch (error) {
    target.textContent = error.message;
  }
}

async function generate(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const button = form.querySelector("button");
  const output = document.querySelector("#generation-result");
  button.disabled = true;
  output.innerHTML = '<p class="status">Verifying checkpoint and running both decoding paths…</p>';
  try {
    const response = await fetch("/api/generate",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({variant:form.querySelector("#model").value,prompt:form.querySelector("#prompt").value,
        tokens:Number(form.querySelector("#tokens").value)})});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "Inference failed.");
    output.innerHTML = '<p class="status">'+safe(name(result.variant))+' · '+safe(result.mode)+' · '+
      (result.exact?"Exact token match":"Token divergence")+' · '+result.prompt_tokens+
      ' input tokens</p><div class="generation">'+["uncached","cached"].map(mode=>{
        const item = result[mode];
        return '<article><h3>'+mode[0].toUpperCase()+mode.slice(1)+'</h3><p class="timing"><strong>'+f(item.milliseconds,1)+
          ' ms</strong> · '+f(item.tokens_per_second,1)+' tok/s</p><pre class="continuation">'+safe(item.text)+'</pre><pre aria-label="Generated token IDs">'+
          item.token_ids.join(" ")+'</pre></article>';
      }).join("")+'</div><p class="source">Checkpoint SHA-256 '+safe(result.checkpoint_sha256)+'</p>';
  } catch (error) {
    output.innerHTML = '<p class="error">'+safe(error.message)+' The archived receipt remains available below.</p>';
  } finally {
    button.disabled = false;
  }
}

function trace() {
  return header("Provenance", "Evidence and reproduction",
    "Review the source archive, metric calculations and scope of each claim from the files used to build this interface.") +
    '<dl>'+[
      ["Review package",href("/review/HANDOFF.md","Supervisor handoff")],
      ["University files",href("/review/SUBMISSION.md","Exact submission list")],
      ["Rubric mapping",href("/review/RUBRIC.md","Instructor criteria and deliverables")],
      ["Claim mapping",href("/review/CLAIMS.md","Evidence by scientific claim")],
      ["Source hashes",href(evidence+"source-manifest.json","Release evidence manifest")],
      ["Validation",href(validation+"evidence_manifest.json","Official training and checkpoint source")],
      ["Test",href(evidence+"held-out/registration.json","Frozen held-out registration")],
      ["Cache",href(evidence+"cache/registration.json","Frozen benchmark registration")],
      ["Legacy study",href("/results/phase1/metrics.json","Phase 1 evidence")]
    ].map(([label, link])=>'<dt>'+label+'</dt><dd>'+link+'</dd>').join("")+'</dl>';
}

const views = {overview, architecture, runs, learning, controller, test, calibration, cache, demo, evidence:trace};
function navigate() {
  const route = location.hash.slice(1);
  const key = Object.hasOwn(views, route) ? route : "overview";
  document.querySelectorAll("nav a").forEach(a=>{
    if (a.hash==="#"+key) a.setAttribute("aria-current","page");
    else a.removeAttribute("aria-current");
  });
  main.innerHTML = views[key]();
  if (key === "runs") {
    renderRuns();
    main.querySelectorAll("select").forEach(el=>el.addEventListener("change",renderRuns));
  }
  main.querySelector("#generate")?.addEventListener("submit",generate);
  main.querySelector("#archived-rehearsal")?.addEventListener("toggle",showRehearsal);
  window.scrollTo(0,0);
}

Promise.all([fetch("/dashboard/data.json"),fetch("/api/status")])
  .then(responses=>Promise.all(responses.map(response=>{
    if (!response.ok) throw new Error("The local evidence files could not be loaded.");
    return response.json();
  })))
  .then(([archive,status])=>{
    data = archive;
    live = status.live;
    addEventListener("hashchange",navigate);
    navigate();
  })
  .catch(error=>{main.innerHTML='<p class="error">'+safe(error.message)+'</p>';});
