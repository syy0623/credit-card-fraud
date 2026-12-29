"""Build a static, GitHub Pages-friendly interactive dashboard from pipeline outputs."""
from pathlib import Path
import json
import pandas as pd


def _records(path):
    p = Path(path)
    return pd.read_csv(p).replace({float('inf'): None, float('-inf'): None}).to_dict(orient='records') if p.exists() else []


def build_dashboard(output_root: Path = Path('outputs'), docs_dir: Path = Path('docs')):
    output_root, docs_dir = Path(output_root), Path(docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / 'dashboard_summary.json'
    summary = json.loads(summary_path.read_text(encoding='utf-8')) if summary_path.exists() else {}
    quality_path = output_root / 'data_quality' / 'data_quality_report.md'
    quality_text = quality_path.read_text(encoding='utf-8') if quality_path.exists() else ''
    metrics = _records(output_root / 'model_metrics.csv')
    thresholds = _records(output_root / 'threshold_analysis' / 'validation_threshold_metrics.csv')
    strategies = _records(output_root / 'threshold_analysis' / 'test_strategy_metrics.csv')
    costs = _records(output_root / 'cost_analysis' / 'test_cost_scenario_metrics.csv')
    topk = _records(output_root / 'topk' / 'topk_review_analysis.csv')
    split = _records(output_root / 'split_distribution.csv')
    data = {"summary": summary, "metrics": metrics, "thresholds": thresholds,
            "strategies": strategies, "costs": costs, "topk": topk, "split": split}
    payload = json.dumps(data, ensure_ascii=False).replace('</', '<\\/')
    html = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Credit Card Fraud Analytics</title><meta name="description" content="信用卡欺诈识别、模型评估与风险阈值决策分析">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
:root{--bg:#f4f7fb;--card:#fff;--ink:#182230;--muted:#64748b;--line:#e5eaf1;--blue:#2864dc;--teal:#0f9d8a;--orange:#e07a45;--red:#d9534f}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}.wrap{max-width:1240px;margin:auto;padding:28px 22px 60px}.hero{background:linear-gradient(120deg,#12243b,#1e4774);color:#fff;border-radius:22px;padding:34px 36px;margin-bottom:22px}.eyebrow{font-size:12px;letter-spacing:.12em;text-transform:uppercase;color:#b8d2f4}.hero h1{font-size:clamp(28px,4vw,42px);margin:8px 0}.hero p{color:#d7e4f4;max-width:760px;margin:0}.notice{font-size:12px;color:#d7e4f4;margin-top:16px}.kpis{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0 26px}.card,.panel{background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:0 5px 20px #1d35570a}.kpi{padding:18px 20px}.kpi .label{color:var(--muted);font-size:13px}.kpi .value{font-size:29px;font-weight:750;margin-top:4px}.section{margin-top:28px}.section h2{font-size:21px;margin:0 0 5px}.sub{color:var(--muted);font-size:13px;margin:0 0 14px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}.panel{padding:16px;min-width:0}.panel h3{font-size:15px;margin:0 0 6px}.chart{height:330px}.wide{grid-column:1/-1}.table-wrap{overflow:auto}table{border-collapse:collapse;width:100%;font-size:13px}th,td{text-align:left;padding:10px 11px;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--muted);font-weight:650;background:#f8fafc}.pill{display:inline-block;background:#edf4ff;color:#2458b7;border-radius:20px;padding:3px 9px;font-size:12px}.foot{color:var(--muted);font-size:12px;margin-top:28px;border-top:1px solid var(--line);padding-top:18px}a{color:#b8d2f4}@media(max-width:800px){.kpis{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}.wide{grid-column:auto}.hero{padding:26px 22px}.chart{height:290px}}@media(max-width:430px){.wrap{padding:16px 12px 40px}.kpi{padding:14px}.kpi .value{font-size:23px}}
</style></head><body><main class="wrap"><header class="hero"><div class="eyebrow">Data Science · Risk Analytics</div><h1>Credit Card Fraud Analytics</h1><p>从数据质量检查、不平衡分类实验，到风险阈值、成本权衡与人工审核容量分析，展示一套可复现的离线欺诈识别研究流程。</p><div class="notice">Kaggle 公开脱敏数据 · 非银行生产数据 · 无线上拦截或真实 A/B 实验</div></header>
<section class="kpis" id="kpis"></section>
<section class="section"><h2>01 · 数据画像</h2><p class="sub">先理解类别不平衡与数据划分，避免只看模型分数。</p><div class="grid"><div class="panel"><h3>正常与欺诈交易分布</h3><div id="classChart" class="chart"></div></div><div class="panel"><h3>训练 / 验证 / 测试集分布</h3><div id="splitChart" class="chart"></div></div></div></section>
<section class="section"><h2>02 · 模型实验对比</h2><p class="sub">以验证集 AP 选择方案；测试集指标仅用于最终评估。AP 为 Average Precision。</p><div class="grid"><div class="panel"><h3>测试集 Average Precision</h3><div id="apChart" class="chart"></div></div><div class="panel"><h3>测试集 ROC-AUC</h3><div id="rocChart" class="chart"></div></div><div class="panel wide"><h3>模型指标明细</h3><div id="metricTable" class="table-wrap"></div></div></div></section>
<section class="section"><h2>03 · 风险阈值决策</h2><p class="sub">阈值只在验证集上选择，再锁定阈值到测试集评估。</p><div class="grid"><div class="panel"><h3>验证集 Precision / Recall / F1</h3><div id="thresholdChart" class="chart"></div></div><div class="panel"><h3>测试集不同策略表现</h3><div id="strategyChart" class="chart"></div></div><div class="panel"><h3>F1 平衡策略 · 测试集混淆矩阵</h3><div id="confusionChart" class="chart"></div></div><div class="panel wide"><h3>测试集策略混淆矩阵指标</h3><div id="strategyTable" class="table-wrap"></div></div></div></section>
<section class="section"><h2>04 · 成本与人工审核容量</h2><p class="sub">成本权重为研究假设；Top-K 表示按模型分数排序的审核名额模拟，不代表真实业务配置。</p><div class="grid"><div class="panel"><h3>假设成本情景</h3><div id="costChart" class="chart"></div></div><div class="panel"><h3>Top-K 人工审核命中表现</h3><div id="topkChart" class="chart"></div></div><div class="panel wide"><h3>成本情景明细</h3><div id="costTable" class="table-wrap"></div></div></div></section>
<footer class="foot">研究边界：V1–V28 为 PCA 脱敏特征，不具备直接业务语义；重复记录不自动删除；模型概率未经校准不应直接视为真实风险概率。图表数据来自本项目 outputs 目录。<br>Built for portfolio demonstration · GitHub Pages</footer></main>
<script>const D=__DATA__;const S=D.summary||{};const ds=S.dataset||{};const selected=S.selected_experiment||'N/A';const fmt=(x,n=3)=>Number(x??0).toFixed(n);const pct=x=>(100*Number(x??0)).toFixed(2)+'%';const el=id=>document.getElementById(id);const layout={margin:{l:48,r:18,t:18,b:55},paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{color:'#526174',size:11},xaxis:{gridcolor:'#edf1f6'},yaxis:{gridcolor:'#edf1f6'},legend:{orientation:'h',y:-.22}};const config={responsive:true,displaylogo:false};function chart(id,traces,extra={}){Plotly.newPlot(el(id),traces,{...layout,...extra},config)}function table(id,cols,rows){el(id).innerHTML='<table><thead><tr>'+cols.map(c=>'<th>'+c[1]+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+cols.map(c=>'<td>'+((r[c[0]]??'—'))+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
el('kpis').innerHTML=[['Transactions',Number(ds.rows||0).toLocaleString()],['Fraud transactions',Number(ds.fraud_count||0).toLocaleString()],['Fraud ratio',pct(ds.fraud_ratio)],['Selected experiment',selected]].map(x=>'<div class="card kpi"><div class="label">'+x[0]+'</div><div class="value">'+x[1]+'</div></div>').join('');
chart('classChart',[{type:'bar',x:['Normal','Fraud'],y:[(ds.rows||0)-(ds.fraud_count||0),ds.fraud_count||0],marker:{color:['#2864dc','#e07a45']},text:[((1-(ds.fraud_ratio||0))*100).toFixed(2)+'%',pct(ds.fraud_ratio)],textposition:'auto'}],{yaxis:{type:'log',title:'Transactions (log scale)',gridcolor:'#edf1f6'}});
chart('splitChart',[{type:'bar',x:D.split.map(x=>x.split),y:D.split.map(x=>x.rows),marker:{color:['#2864dc','#0f9d8a','#e07a45']},text:D.split.map(x=>Number(x.rows).toLocaleString()),textposition:'auto'}],{yaxis:{title:'Rows'}});
const M=D.metrics||[];chart('apChart',[{type:'bar',x:M.map(x=>x.experiment),y:M.map(x=>x.test_AP),marker:{color:M.map(x=>x.experiment===selected?'#0f9d8a':'#6b91d8')},text:M.map(x=>fmt(x.test_AP)),textposition:'outside'}],{yaxis:{range:[0,1],title:'Average Precision'}});chart('rocChart',[{type:'bar',x:M.map(x=>x.experiment),y:M.map(x=>x.test_ROC_AUC),marker:{color:'#6b91d8'},text:M.map(x=>fmt(x.test_ROC_AUC)),textposition:'outside'}],{yaxis:{range:[0,1],title:'ROC-AUC'}});
table('metricTable',[['experiment','Experiment'],['model','Model'],['sampling','Sampling'],['validation_AP','Validation AP'],['test_AP','Test AP'],['test_ROC_AUC','Test ROC-AUC'],['test_Precision','Precision@0.5'],['test_Recall','Recall@0.5'],['test_F1','F1@0.5']],M.map(x=>({...x,validation_AP:fmt(x.validation_AP),test_AP:fmt(x.test_AP),test_ROC_AUC:fmt(x.test_ROC_AUC),test_Precision:fmt(x.test_Precision),test_Recall:fmt(x.test_Recall),test_F1:fmt(x.test_F1)})));
const T=D.thresholds||[];chart('thresholdChart',[{type:'scatter',mode:'lines',x:T.map(x=>x.threshold),y:T.map(x=>x.precision),name:'Precision',line:{color:'#2864dc'}},{type:'scatter',mode:'lines',x:T.map(x=>x.threshold),y:T.map(x=>x.recall),name:'Recall',line:{color:'#e07a45'}},{type:'scatter',mode:'lines',x:T.map(x=>x.threshold),y:T.map(x=>x.f1),name:'F1',line:{color:'#0f9d8a'}}],{xaxis:{type:'log',title:'Threshold (log scale)',gridcolor:'#edf1f6'},yaxis:{range:[0,1],title:'Score'}});
const R=D.strategies||[];chart('strategyChart',[{type:'bar',x:R.map(x=>x.strategy),y:R.map(x=>x.test_Recall),name:'Recall',marker:{color:'#2864dc'}},{type:'bar',x:R.map(x=>x.strategy),y:R.map(x=>x.test_Precision),name:'Precision',marker:{color:'#e07a45'}}],{barmode:'group',yaxis:{range:[0,1],title:'Score'}});const B=R.find(x=>x.strategy==='balanced_f1')||R[0];if(B){chart('confusionChart',[{type:'heatmap',z:[[B.test_TN,B.test_FP],[B.test_FN,B.test_TP]],x:['Predicted normal','Predicted fraud'],y:['Actual normal','Actual fraud'],colorscale:'Blues',showscale:false,text:[[B.test_TN,B.test_FP],[B.test_FN,B.test_TP]],texttemplate:'%{text}',hovertemplate:'%{y}<br>%{x}: %{z}<extra></extra>'}],{yaxis:{autorange:'reversed'}})};table('strategyTable',[['strategy','Strategy'],['threshold_selected_on_validation','Validation threshold'],['test_Precision','Test precision'],['test_Recall','Test recall'],['test_F1','Test F1'],['test_FP','False positives'],['test_FN','False negatives']],R.map(x=>({...x,threshold_selected_on_validation:fmt(x.threshold_selected_on_validation,5),test_Precision:fmt(x.test_Precision),test_Recall:fmt(x.test_Recall),test_F1:fmt(x.test_F1)})));
const C=D.costs||[];chart('costChart',[{type:'bar',x:C.map(x=>x.scenario),y:C.map(x=>x.validation_assumed_cost),marker:{color:'#e07a45'},text:C.map(x=>x.validation_assumed_cost),textposition:'auto'}],{yaxis:{title:'Assumed cost'}});table('costTable',[['scenario','Scenario'],['threshold_selected_on_validation','Threshold'],['assumed_C_FN','C_FN'],['assumed_C_FP','C_FP'],['test_FN','Test FN'],['test_FP','Test FP']],C.map(x=>({...x,threshold_selected_on_validation:fmt(x.threshold_selected_on_validation,5)})));
const K=D.topk||[];chart('topkChart',[{type:'scatter',mode:'lines+markers',x:K.map(x=>x.top_k),y:K.map(x=>x.precision_at_k),name:'Precision@K',line:{color:'#2864dc'}},{type:'scatter',mode:'lines+markers',x:K.map(x=>x.top_k),y:K.map(x=>x.recall_at_k),name:'Recall@K',line:{color:'#0f9d8a'}}],{xaxis:{title:'Review capacity (K)',gridcolor:'#edf1f6'},yaxis:{range:[0,1],title:'Score'}});
</script></body></html>'''.replace('__DATA__', payload)
    (docs_dir / 'index.html').write_text(html, encoding='utf-8')
    return docs_dir / 'index.html'

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', default='outputs')
    parser.add_argument('--docs', default='docs')
    args = parser.parse_args()
    print(build_dashboard(Path(args.output), Path(args.docs)))
