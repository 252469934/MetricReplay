"""Render a self-contained audit report from a MetricReplay receipt."""

import html
import json


def _escape(value):
    return html.escape(str(value), quote=True)


def _copy(english, chinese):
    return (
        f'<span class="copy-en" lang="en">{_escape(english)}</span>'
        f'<span class="copy-zh" lang="zh-CN">{_escape(chinese)}</span>'
    )


def _value(value):
    return _escape(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _number(value, signed=False):
    return "—" if value is None else format(value, "+.10g" if signed else ".10g")


def _winner(configuration):
    if configuration["winner"] is not None:
        return _escape(configuration["winner"])
    return _copy("Tie", "并列") if configuration["valid"] else "—"


def _rules(configuration):
    if not configuration["changes"]:
        return _copy("Baseline rules", "基准规则")
    return ", ".join(f"<code>{_escape(rule)}</code>" for rule in configuration["changes"])


def _status(configuration):
    if not configuration["valid"]:
        return _copy("Excluded", "已排除")
    if configuration["flip"]:
        return _copy("Reversal", "排名反转")
    if configuration["winner"] is None:
        return _copy("Tie", "并列")
    return _copy("Scored", "已评分")


def _outcome(receipt):
    if receipt["outcome"] == "baseline_tie":
        return (
            _copy("The baseline is a tie", "基准配置下两组结果并列"),
            _copy(
                "A strict reversal needs a baseline winner outside the declared tie margin.",
                "严格的排名反转要求基准配置的领先分差超过预先声明的并列容差。",
            ),
        )
    if receipt["outcome"] == "no_flip":
        return (
            _copy("No reversal in the tested configurations", "已测试的配置中未发现排名反转"),
            _copy(
                "The opposite model did not win strictly under any valid combination of the declared rule changes.",
                "在已声明规则的所有有效组合中，另一模型均未取得超过并列容差的领先。",
            ),
        )
    size = receipt["minimum_changes"]
    rule_word = "rule change" if size == 1 else "rule changes"
    return (
        _copy(f"The ranking reverses with {size} {rule_word}", f"最少切换 {size} 项规则即可反转排名"),
        _copy(
            "The saved predictions and masks were held fixed. Every smaller valid combination was checked.",
            "预测分数图与掩码保持固定。所有规则切换更少的有效组合均已检查。",
        ),
    )


def _endpoint(configuration, study, english, chinese):
    scores = configuration["scores"] or {}
    score_rows = "".join(
        f'<div><dt>{_escape(model)}</dt><dd>{_number(scores.get(model))}</dd></div>'
        for model in study["models"]
    )
    return f"""
      <article class="endpoint">
        <h3>{_copy(english, chinese)} <code>{_escape(configuration['id'])}</code></h3>
        <p class="result">{_copy('Winner', '领先模型')} <strong>{_winner(configuration)}</strong></p>
        <dl class="score-list">{score_rows}</dl>
      </article>"""


def _rule_table(delta):
    if not delta:
        return f"<p>{_copy('Both endpoints use the same rules.', '两端使用相同的评分规则。')}</p>"
    rows = "".join(
        f"<tr><th scope='row'><code>{_escape(rule)}</code></th>"
        f"<td><code>{_value(change['baseline'])}</code></td>"
        f"<td><code>{_value(change['target'])}</code></td></tr>"
        for rule, change in delta.items()
    )
    return f"""<div class="table-wrap"><table>
      <thead><tr><th scope="col">{_copy('Rule', '规则')}</th>
      <th scope="col">{_copy('Baseline', '基准')}</th><th scope="col">{_copy('Target', '目标')}</th></tr></thead>
      <tbody>{rows}</tbody></table></div>"""


def _matrix(configurations, models, witness_ids):
    headers = "".join(f'<th scope="col" class="num">{_escape(model)}</th>' for model in models)
    rows = []
    for configuration in configurations:
        scores = configuration["scores"] or {}
        score_cells = "".join(f'<td class="num">{_number(scores.get(model))}</td>' for model in models)
        identifier = _escape(configuration["id"])
        reason = configuration["reason"]
        explanation = f'<small class="reason">{_escape(reason)}</small>' if reason else ""
        emphasis = ' class="witness-row"' if configuration["id"] in witness_ids else ""
        rows.append(f"""
          <tr id="config-{identifier}"{emphasis}>
            <th scope="row"><code>{identifier}</code></th><td>{_rules(configuration)}{explanation}</td>
            {score_cells}<td class="num">{_number(configuration['gap'], signed=True)}</td>
            <td>{_winner(configuration)}</td><td>{_status(configuration)}</td>
          </tr>""")
    return f"""<div class="table-wrap" tabindex="0"><table>
      <thead><tr><th scope="col">{_copy('Configuration', '配置')}</th>
      <th scope="col">{_copy('Rules taken from target', '切换至目标值的规则')}</th>{headers}
      <th scope="col" class="num">{_copy('Score gap', '分差')}</th>
      <th scope="col">{_copy('Winner', '领先模型')}</th><th scope="col">{_copy('Status', '状态')}</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table></div>"""


def _curve_section(receipt, configurations):
    curves = receipt["curves"]
    if not curves:
        return ""
    curve_ids = set(curve["configuration"] for curve in curves)
    default_id = next(iter(receipt["witnesses"]), receipt["target_id"])
    if default_id not in curve_ids:
        default_id = curves[0]["configuration"]
    selectors = []
    for entry in receipt["configurations"]:
        identifier = entry["id"]
        if identifier not in curve_ids:
            continue
        label = identifier
        if entry["changes"]:
            label += " · " + ", ".join(entry["changes"])
        selected = " selected" if identifier == default_id else ""
        selectors.append(f'<option value="{_escape(identifier)}"{selected}>{_escape(label)}</option>')

    payload = {
        "baseline": receipt["baseline_id"],
        "models": receipt["study"]["models"],
        "curves": curves,
        "scores": {identifier: entry["category_scores"] for identifier, entry in configurations.items() if identifier in curve_ids},
    }
    # JSON script elements use raw text, so entity escaping would corrupt the data.
    encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    return f"""
      <section class="panel" aria-labelledby="curves-title">
        <h2 id="curves-title">{_copy('PRO curves', 'PRO 曲线')}</h2>
        <p class="muted">{_copy('The plot shows preview points from the recorded curves. Scores use the full curves.', '图表显示曲线的预览采样点，分数使用完整曲线计算。')}</p>
        <div class="controls">
          <label for="plot-config">{_copy('Configuration', '配置')}<select id="plot-config">{''.join(selectors)}</select></label>
          <label for="plot-category">{_copy('Category', '类别')}<select id="plot-category"></select></label>
          <label class="toggle" for="plot-overlay"><input type="checkbox" id="plot-overlay" checked>{_copy('Show baseline', '叠加基准曲线')}</label>
        </div>
        <noscript><p>{_copy('Enable JavaScript to switch curves. The score table remains available below.', '启用 JavaScript 后可切换曲线。下方的分数表仍可查看。')}</p></noscript>
        <figure class="chart">
          <canvas id="curve-plot" role="img" aria-label="Per-region overlap versus false-positive rate"></canvas>
          <figcaption id="curve-legend" aria-live="polite"></figcaption>
        </figure>
        <div id="curve-summary" class="curve-summary" aria-live="polite"></div>
        <script type="application/json" id="curve-data">{encoded}</script>
      </section>"""


def _category_comparisons(receipt, baseline, configurations):
    study = receipt["study"]
    left, right = study["models"]
    baseline_scores = baseline["category_scores"] or {}
    baseline_results = baseline["category_results"] or {}
    candidates = receipt["witnesses"] or [receipt["target_id"]]
    tables = []
    for identifier in candidates:
        if identifier == baseline["id"]:
            continue
        candidate = configurations[identifier]
        candidate_scores = candidate["category_scores"] or {}
        candidate_results = candidate["category_results"] or {}
        rows = []
        for category in study["categories"]:
            name = category["name"]
            if name not in baseline_results or name not in candidate_results:
                continue
            before, after = baseline_scores[name], candidate_scores[name]
            previous_winner = baseline_results[name]["winner"]
            winner = candidate_results[name]["winner"]
            if previous_winner is None or winner is None:
                status = _copy("Tie in at least one configuration", "至少一个配置并列")
            elif previous_winner != winner:
                status = _copy("Reversal", "排名反转")
            else:
                status = _copy("Same winner", "领先模型相同")
            rows.append(f"""<tr><th scope="row">{_escape(name)}</th>
              <td class="num">{_number(before[left])}</td><td class="num">{_number(before[right])}</td>
              <td class="num">{_number(after[left])}</td><td class="num">{_number(after[right])}</td>
              <td>{status}</td></tr>""")
        if rows:
            initially_open = " open" if not tables else ""
            tables.append(f"""<details{initially_open}>
              <summary><code>{_escape(baseline['id'])} → {_escape(identifier)}</code></summary>
              <div class="table-wrap"><table><thead><tr>
                <th scope="col">{_copy('Category', '类别')}</th>
                <th scope="col" class="num">{_escape(left)} <code>{_escape(baseline['id'])}</code></th>
                <th scope="col" class="num">{_escape(right)} <code>{_escape(baseline['id'])}</code></th>
                <th scope="col" class="num">{_escape(left)} <code>{_escape(identifier)}</code></th>
                <th scope="col" class="num">{_escape(right)} <code>{_escape(identifier)}</code></th>
                <th scope="col">{_copy('Category ordering', '类别内排名')}</th>
              </tr></thead><tbody>{''.join(rows)}</tbody></table></div>
            </details>""")
    if not tables:
        return ""
    return f"""
      <section class="panel" aria-labelledby="category-title">
        <h2 id="category-title">{_copy('Category comparisons', '各类别评分对照')}</h2>
        {''.join(tables)}
      </section>"""


def _provenance(study):
    categories = "".join(
        f"<tr><th scope='row'>{_escape(category['name'])}</th>"
        f"<td class='num'>{_escape(category['samples'])}</td><td class='num'>{_escape(category['defective'])}</td></tr>"
        for category in study["categories"]
    )
    inputs = _escape(json.dumps(study["inputs"], ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    return f"""
      <div class="table-wrap"><table>
        <thead><tr><th scope="col">{_copy('Category', '类别')}</th>
        <th scope="col" class="num">{_copy('Samples', '样本数')}</th>
        <th scope="col" class="num">{_copy('Samples with defects', '含缺陷样本数')}</th></tr></thead>
        <tbody>{categories}</tbody>
      </table></div>
      <details><summary>{_copy('Recorded inputs', '已记录输入')}</summary><pre>{inputs}</pre></details>"""


def render_report(receipt: dict) -> str:
    """Return offline HTML for a complete MetricReplay audit receipt."""
    study = receipt["study"]
    margin = _escape(study["margin_decimal"]) if "margin_decimal" in study else _value(study["margin"])
    configurations = {entry["id"]: entry for entry in receipt["configurations"]}
    witnesses = receipt["witnesses"]
    title, explanation = _outcome(receipt)
    baseline = configurations[receipt["baseline_id"]]
    target = configurations[receipt["target_id"]]
    baseline_card = _endpoint(baseline, study, "Baseline", "基准配置")
    target_card = _endpoint(target, study, "Target", "目标配置")
    witness_panel = ""
    if witnesses:
        items = "".join(
            f'<li><a href="#config-{_escape(identifier)}"><code>{_escape(identifier)}</code></a> '
            f"<span>{_rules(configurations[identifier])}</span></li>"
            for identifier in witnesses
        )
        witness_panel = f"""
        <div class="witnesses"><h3>{_copy('Minimum reversal combinations', '最小排名反转组合')}</h3><ul>{items}</ul></div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{_escape(study['name'])} | MetricReplay</title>
  <style>{_STYLE}</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <strong>MetricReplay</strong>
    <label for="language">Language / 语言
      <select id="language"><option value="en">English</option><option value="zh-CN">简体中文</option></select>
    </label>
  </header>
  <main>
    <section class="intro" aria-labelledby="outcome-title">
      <p class="study">{_escape(study['name'])}</p>
      <h1 id="outcome-title">{title}</h1>
      <p class="lede">{explanation}</p>
      <dl class="meta">
        <div><dt>{_copy('Metric', '指标')}</dt><dd>{_escape(study['metric'])}</dd></div>
        <div><dt>{_copy('Valid combinations', '有效组合')}</dt><dd>{_escape(receipt['valid_combinations'])} / {_escape(receipt['total_combinations'])}</dd></div>
        <div><dt>{_copy('Tie margin', '并列容差')}</dt><dd>{margin}</dd></div>
      </dl>
    </section>

    <section class="panel" aria-labelledby="protocol-title">
      <h2 id="protocol-title">{_copy('Scoring rules', '评分规则')}</h2>
      <div class="endpoints">{baseline_card}{target_card}</div>
      {witness_panel}
      {_rule_table(study['delta'])}
    </section>

    {_curve_section(receipt, configurations)}

    {_category_comparisons(receipt, baseline, configurations)}

    <section class="panel" aria-labelledby="matrix-title">
      <h2 id="matrix-title">{_copy('All evaluated combinations', '所有评测组合')}</h2>
      <p class="muted">{_copy('The score gap is the first model’s score minus the second model’s score.', '分差等于第一列模型分数减去第二列模型分数。')}</p>
      {_matrix(receipt['configurations'], study['models'], set(witnesses))}
    </section>

    <section class="panel" aria-labelledby="data-title">
      <h2 id="data-title">{_copy('Dataset and inputs', '数据集与输入')}</h2>
      {_provenance(study)}
    </section>
  </main>
  <footer>MetricReplay {_escape(receipt['tool_version'])} · {_copy('Audit receipt', '审计凭证')} {_escape(receipt['schema_version'])}</footer>
</div>
<script>{_SCRIPT}</script>
</body>
</html>
"""


_STYLE = """
:root {
  color-scheme: light;
  --background: #f6f5f0;
  --paper: #fffefa;
  --ink: #1c241e;
  --subtle: #4f5b51;
  --line: #d6dbd0;
  --green: #205b48;
  --pale: #eaf2ec;
  --accent: #a14523;
  font: 16px/1.55 system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
* { box-sizing: border-box; }
body { margin: 0; color: var(--ink); background: var(--background); }
html[lang="en"] .copy-zh, html[lang="zh-CN"] .copy-en { display: none; }
.shell { width: min(1120px, calc(100% - 48px)); margin-inline: auto; }
.topbar { display: flex; justify-content: space-between; align-items: center; gap: 12px; min-height: 74px; border-bottom: 1px solid var(--line); }
.topbar strong { color: var(--green); font-size: 1.1rem; font-weight: 750; }
.topbar label { display: flex; align-items: center; gap: 10px; color: var(--subtle); font-size: .86rem; }
.intro { padding: clamp(36px, 7vw, 82px) 0 30px; }
.study { margin: 0 0 8px; color: var(--green); font-weight: 690; overflow-wrap: anywhere; }
h1 { max-width: 950px; margin: 0; font-size: clamp(2rem, 5.3vw, 4.3rem); letter-spacing: -.04em; line-height: 1.07; }
h2 { margin: 0 0 14px; font-size: clamp(1.38rem, 2.75vw, 1.85rem); letter-spacing: -.02em; line-height: 1.25; }
h3 { margin: 0 0 8px; font-size: 1rem; }
.lede { margin: 16px 0 0; max-width: 68ch; font-size: 1.08rem; color: var(--subtle); }
.meta { display: grid; grid-template-columns: repeat(auto-fit, minmax(138px, 1fr)); margin: 32px 0 0; max-width: 670px; border-block: 1px solid var(--line); }
.meta div { padding: 12px 12px 12px 0; }
dt, .muted, .reason { color: var(--subtle); }
.meta dt { font-size: .84rem; }
dd { margin: 0; font-variant-numeric: tabular-nums; font-weight: 700; }
.panel { background: var(--paper); padding: clamp(16px, 3.1vw, 34px); border: 1px solid var(--line); border-radius: 14px; margin-bottom: 16px; }
.panel > .muted { margin: -5px 0 19px; }
.endpoints { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 13px; margin-bottom: 20px; }
.endpoint { padding: 16px; border: 1px solid var(--line); border-radius: 8px; min-width: 0; }
.endpoint h3 { display: flex; align-items: baseline; justify-content: space-between; gap: 10px; }
.endpoint h3 code { color: var(--subtle); font-weight: normal; }
.result { margin: 0 0 10px; color: var(--subtle); font-size: .95rem; }
.result strong { color: var(--ink); overflow-wrap: anywhere; }
.score-list { margin: 0; }
.score-list div { display: flex; justify-content: space-between; align-items: baseline; gap: 10px; padding: 3px 0; }
.score-list dt { overflow-wrap: anywhere; }
.score-list dd { white-space: nowrap; }
.witnesses { margin: 0 0 18px; padding: 13px 15px; border: 1px solid #b2c6b7; border-radius: 8px; background: var(--pale); }
.witnesses h3 { margin-bottom: 5px; }
.witnesses ul { margin: 0; padding-left: 21px; }
.witnesses li { padding: 3px 0; overflow-wrap: anywhere; }
.witnesses li a { margin-right: 8px; }
a { color: var(--green); text-underline-offset: .2em; }
:focus-visible { outline: 2px solid var(--green); outline-offset: 3px; }
.table-wrap { overflow: auto; }
table { width: 100%; border-collapse: collapse; font-size: .94rem; }
thead { background: #eeefe9; }
th, td { text-align: left; border-bottom: 1px solid var(--line); padding: 9px 11px; vertical-align: top; }
th { font-weight: 700; }
th[scope="row"] { overflow-wrap: anywhere; }
td { overflow-wrap: anywhere; }
.num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
code, pre { font-family: ui-monospace, "Cascadia Code", Consolas, monospace; font-size: .9em; }
.reason { display: block; margin-top: 4px; }
.witness-row { background: var(--pale); }
tr:target { outline: 2px solid var(--green); outline-offset: -2px; }
.controls { display: flex; align-items: end; flex-wrap: wrap; gap: 12px; margin-bottom: 15px; }
.controls label { display: grid; gap: 4px; color: var(--subtle); font-size: .9rem; min-width: 0; }
.controls .toggle { display: flex; align-items: center; gap: 6px; min-height: 35px; }
select { max-width: min(360px, 100%); min-height: 35px; padding: 4px 8px; border: 1px solid #aab4aa; border-radius: 6px; background: var(--paper); color: var(--ink); font: inherit; }
input[type="checkbox"] { accent-color: var(--green); }
.chart { margin: 0; padding: 8px 8px 12px; border: 1px solid var(--line); border-radius: 8px; }
canvas { width: 100%; height: clamp(215px, 42vw, 365px); display: block; }
figcaption { display: flex; flex-wrap: wrap; justify-content: center; gap: 6px 16px; font-size: .8rem; color: var(--subtle); }
.legend-item { display: inline-flex; align-items: center; gap: 5px; overflow-wrap: anywhere; }
.legend-line { width: 22px; border-top: 2px solid; flex-shrink: 0; }
.curve-summary { margin-top: 11px; color: var(--subtle); font-size: .88rem; font-variant-numeric: tabular-nums; }
details { margin-top: 14px; }
summary { width: fit-content; font-weight: 650; cursor: pointer; }
pre { margin-bottom: 0; padding: 12px; overflow: auto; background: #eeefe9; border-radius: 6px; }
footer { margin: 17px 0 35px; font-size: .83rem; color: var(--subtle); }
@media (max-width: 580px) {
  .shell { width: calc(100% - 24px); }
  .topbar { min-height: 60px; }
  .topbar label { font-size: .75rem; }
  .endpoints { grid-template-columns: 1fr; }
  .meta { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  th, td { padding: 8px; }
}
@media print {
  body, .panel { background: white; }
  .shell { width: 100%; }
  .topbar label, .controls { display: none; }
  .intro { padding-top: 20px; }
  h1 { font-size: 27px; }
  h2, h3 { break-after: avoid-page; }
  tr { break-inside: avoid; }
}
"""


_SCRIPT = """
(() => {
  const language = document.getElementById('language');
  const dataElement = document.getElementById('curve-data');
  const localized = (english, chinese) => language.value === 'zh-CN' ? chinese : english;
  language.addEventListener('change', () => {
    document.documentElement.lang = language.value;
  });
  if (!dataElement) return;

  const { baseline, models, curves, scores } = JSON.parse(dataElement.textContent);
  const config = document.getElementById('plot-config');
  const category = document.getElementById('plot-category');
  const overlay = document.getElementById('plot-overlay');
  const canvas = document.getElementById('curve-plot');
  const legend = document.getElementById('curve-legend');
  const summary = document.getElementById('curve-summary');
  const palette = ['#205b48', '#a14523'];
  const context = canvas.getContext('2d');

  function updateCategories() {
    const previous = category.value;
    const names = [...new Set(curves.filter(curve => curve.configuration === config.value).map(curve => curve.category))];
    category.replaceChildren(...names.map(name => new Option(name, name)));
    if (names.includes(previous)) category.value = previous;
  }

  function render() {
    const selected = curves.filter(curve => curve.category === category.value && curve.configuration === config.value);
    const historical = overlay.checked && config.value !== baseline
      ? curves.filter(curve => curve.category === category.value && curve.configuration === baseline) : [];
    const displayed = [...historical, ...selected];
    legend.replaceChildren(...displayed.map(curve => {
      const item = document.createElement('span');
      item.className = 'legend-item';
      const line = document.createElement('span');
      line.className = 'legend-line';
      line.style.borderTopColor = palette[models.indexOf(curve.model)];
      if (curve.configuration !== config.value) line.style.borderTopStyle = 'dashed';
      item.append(line, `${curve.model} · ${curve.configuration}`);
      return item;
    }));
    const row = scores[config.value]?.[category.value] || {};
    const values = models.filter(model => Object.hasOwn(row, model)).map(model => `${model} ${Number(row[model].toPrecision(10))}`);
    summary.textContent = values.length
      ? `${localized('Category AU-PRO', '该类别的 AU-PRO')} · ${values.join('  /  ')}` : '';
    canvas.setAttribute('aria-label', localized('Per-region overlap versus false-positive rate', '区域重叠率与误报率曲线'));
    if (!context || !displayed.length) return;

    const width = canvas.clientWidth;
    const height = canvas.clientHeight;
    if (width < 120 || height < 120) return;
    const ratio = Math.min(window.devicePixelRatio || 1, 3);
    canvas.width = Math.round(width * ratio);
    canvas.height = Math.round(height * ratio);
    context.setTransform(ratio, 0, 0, ratio, 0, 0);
    const left = width < 480 ? 42 : 53;
    const right = width - 18;
    const top = 15;
    const bottom = height - 43;
    const maxFpr = Math.max(...displayed.map(curve => curve.fpr[curve.fpr.length - 1]));
    const x = value => left + value / maxFpr * (right - left);
    const y = value => bottom - value * (bottom - top);
    context.font = '11px system-ui, sans-serif';
    context.lineWidth = 1;
    context.fillStyle = '#4f5b51';
    context.strokeStyle = '#d6dbd0';
    const percentage = new Intl.NumberFormat(language.value, {
      style: 'percent', maximumSignificantDigits: 4,
    });
    for (let tick = 0; tick <= 4; tick++) {
      const proportion = tick / 4;
      const xTick = x(maxFpr * proportion);
      const yTick = y(proportion);
      context.beginPath();
      context.moveTo(left, yTick);
      context.lineTo(right, yTick);
      context.moveTo(xTick, top);
      context.lineTo(xTick, bottom);
      context.stroke();
      context.textAlign = 'right';
      context.fillText(`${tick * 25}%`, left - 6, yTick + 4);
      context.textAlign = tick === 4 ? 'right' : tick === 0 ? 'left' : 'center';
      context.fillText(percentage.format(maxFpr * proportion), xTick, bottom + 16);
    }
    context.textAlign = 'center';
    context.fillText(localized('False-positive rate (FPR)', '误报率 (FPR)'), (left + right) / 2, height - 7);
    context.save();
    context.translate(10, (top + bottom) / 2);
    context.rotate(-Math.PI / 2);
    context.fillText('PRO', 0, 0);
    context.restore();

    for (const curve of displayed) {
      context.beginPath();
      context.strokeStyle = palette[models.indexOf(curve.model)];
      const historicalCurve = curve.configuration !== config.value;
      context.lineWidth = historicalCurve ? 1.5 : 2.4;
      context.setLineDash(historicalCurve ? [5, 4] : []);
      context.moveTo(x(curve.fpr[0]), y(curve.pro[0]));
      for (let point = 1; point < curve.fpr.length; point++) {
        if (curve.interpolation === 'step') context.lineTo(x(curve.fpr[point]), y(curve.pro[point - 1]));
        context.lineTo(x(curve.fpr[point]), y(curve.pro[point]));
      }
      context.stroke();
    }
    context.setLineDash([]);
  }

  config.addEventListener('change', () => {
    updateCategories();
    render();
  });
  category.addEventListener('change', render);
  overlay.addEventListener('change', render);
  language.addEventListener('change', render);
  window.addEventListener('resize', render);
  updateCategories();
  render();
})();
"""
