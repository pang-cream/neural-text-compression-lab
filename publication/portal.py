"""Build the self-contained navigation page and local sample reader. No network requests."""
import argparse
from html import escape
import json
from pathlib import Path

from publication.article import duration, index
from publication.collect import BASE, EXACT, FAST, FIXED, OLD, PROFILES, SIX, TRIPLE, SIZE, GOAL, read, require
from publication.figures import csv_rows, number

CSS = """
:root{--fg:#142f43;--soft:#4c6375;--green:#006e65;--line:#d3e0e6;--mist:#f3f7f8;--focus:#def2ec}
*{box-sizing:border-box}html{scroll-padding-top:20px}body{margin:0;line-height:1.7;font-family:system-ui,
"PingFang SC","Microsoft YaHei","Noto Sans CJK SC",sans-serif;font-size:16px;color:var(--fg);
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}a{color:var(--green);text-underline-offset:4px}
a:hover{color:#a4461d}a:focus-visible,select:focus-visible,button:focus-visible{outline:3px solid #dc752b;outline-offset:3px}
header{background:#102d40;color:#fff;border-top:6px solid #00a695}header a{color:#a5e8db}
header a:hover{color:#f5d698}header p{color:#c8dbe6;max-width:50em}header span{font-weight:720;color:#99d4c6}
header>div,main,footer{max-width:1216px;margin:auto;padding:32px 32px 24px}
header>div{padding-bottom:40px}h1,h2,h3{line-height:1.35}h1{font-size:clamp(26px,3.8vw,45px);margin:14px 0 8px;
font-weight:730;letter-spacing:-.01em}nav,.links{display:flex;gap:14px 24px;align-items:center;flex-wrap:wrap}
nav{font-size:15px}main{padding-top:0}h2{font-size:26px;margin:0 0 12px}h3{margin:0 0 5px;font-size:18px}
p{margin:8px 0 16px}section{padding:36px 0;border-bottom:1px solid var(--line)}.links{font-size:15px}
.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:23px}.metric{padding-left:17px;border-left:3px solid #07847c}
.metric b{display:block;color:var(--green);font-size:clamp(23px,2.6vw,34px);line-height:1.55}
small,.dim,.metric div,footer{color:var(--soft);font-size:14px}.metric:last-child{border-color:#d26a2e}
.metric:last-child b{color:#9e4b20}.release{display:grid;grid-template-columns:1.35fr 1fr;align-items:center;gap:30px}
.release img{width:100%;height:auto;display:block;border-radius:7px}.release .primary{font-size:20px;font-weight:700}
code{font: .93em/1.6 ui-monospace,Consolas,monospace;background:var(--mist);padding:1px 3px}
.scroll{overflow:auto;margin-block:18px;border:1px solid var(--line);border-radius:8px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px}
td,th{padding:9px 13px;text-align:right}th{background:#17384c;color:#fff;font-weight:640}
td{border-top:1px solid var(--line)}tr:nth-child(even){background:var(--mist)}
tr:hover td{background:var(--focus)}th:first-child,td:first-child,td.left,th.left{text-align:left}
td small{display:block;font-size:12px}.note{color:var(--soft);font-size:14px}
.reader{border:1px solid var(--line);background:var(--mist);border-radius:10px;padding:23px;margin:15px 0 20px}
.controls{display:flex;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:8px}
select,button{font:inherit;font-size:15px;padding:8px 12px;border:1px solid #9fb7c2;color:var(--fg);
background:#fff;border-radius:6px;max-width:100%;cursor:pointer}
#tabs{display:flex;flex-wrap:wrap;gap:6px}button{min-width:39px}button[aria-pressed="true"]{background:var(--green);color:#fff;border-color:var(--green)}
#metadata{font-size:14px;color:var(--soft);margin:8px 0 15px}#preview{background:white;border-radius:7px;padding:7px 19px}
.fragment{display:grid;grid-template-columns:140px minmax(0,1fr);gap:14px;padding:12px 0}
.fragment+.fragment{border-top:1px solid var(--line)}.fragment div{white-space:pre-wrap;word-break:break-all}
.fragment b{color:var(--green);font-size:14px;padding-top:2px}
.diff{background:#ffdfcd;color:#88370d;border-radius:2px}.mark{color:#5a8291}
ul{padding-left:1.4em}li+li{margin-top:6px}footer{padding-block:14px 50px}
@media(max-width:800px){header>div,main,footer{padding-inline:19px}header>div{padding-block:22px 28px}
nav,.links{gap:8px 17px}.cards,.release{grid-template-columns:1fr;gap:20px}.release img{max-width:480px}
section{padding:26px 0}h2{font-size:22px}.reader{padding:12px}#preview{padding-inline:12px}
.fragment{grid-template-columns:1fr;gap:4px;padding:10px 0}button{min-width:36px}
select{width:100%;font-size:14px}td,th{padding:9px 10px}table{font-size:13px}}
"""


def sample_view(folder, models, default):
    records = {}
    for row in csv_rows(folder,"samples"):
        require(row["original"]==row["restored"], "Preview not lossless")
        records.setdefault(row["name"],[]).append(row)
    require(all(len(x)==6 for x in records.values()),"Incomplete preview")
    options="".join(f'<option value="{escape(key)}">{escape(val["label"])}　/　{escape(key)}</option>'
                    for key,val in models.items() if key in records)
    data=json.dumps(records,ensure_ascii=False,separators=(",",":")).replace("<","\\u003c").replace(">","\\u003e")
    return """<section id="samples"><h2>逐段对照</h2>
<p>每组保留六段，既有均匀抽样，也有特意选出的错例。竖线表示占位符，橙色标出与目标字符不同的位置。方框表示预测为转义符，不能直接显示成一个字。</p>
<div id="reader" class="reader" hidden>
<div class="controls"><select id="choose" aria-label="选择一个已验证的实验">"""+options+"""</select>
<div id="tabs" role="group" aria-label="选择第几段"></div></div>
<div id="metadata"></div><div id="preview" aria-live="polite"></div></div>
<noscript>请在下表中选择报告或原文对照。</noscript>
<p class="note">每条样例的原文以归并后目标为准。锚点方案显示已知位置，字形预测已知基础字。在线首选只猜本步基础字，按实际已经恢复的历史滚动预测。错例对准字形或固定模型的错误，不能用于估计整体准确率。</p></section>
<script type="application/json" id="examples">"""+data+"""</script>
<script>
(()=>{
 const get=id=>document.getElementById(id), data=JSON.parse(get('examples').textContent);
 const choice=get('choose'), preview=get('preview');
 const point=s=>s.match(/〈分隔〉|./gsu)||[];
 const rowLabels=[['original','原文（归并目标）'],['predicted','直接预测'],['peer','第二路首选'],
 ['third','第三路首选'],['before_pairs','配对提示前的字形'],['form_prediction','给定基础字的字形'],['restored','最终恢复']];
 function render(index){
   const r=data[choice.value][index], ref=point(r.original);
   get('metadata').textContent='第 '+(index+1)+' / 6 段　·　从零起第 '+Number(r.offset).toLocaleString('zh-CN')+
    ' 个字符　·　'+(r.selection==='error'?'错例':'均匀抽样')+'　·　'+r.preview;
   preview.replaceChildren();
   for(const [field,label] of rowLabels){
     if(!r[field])continue;
     const line=document.createElement('div'), key=document.createElement('b'), text=document.createElement('div');
     key.textContent=field==='predicted'&&r.peer?'第一路首选':label;
     line.className='fragment';line.append(key,text);
     for(const [i,v] of point(r[field]).entries()){
       const ch=document.createElement('span');
       ch.textContent=v==='〈分隔〉'?'｜':v;
       if(v!==ref[i])ch.className='diff';else if(v==='〈分隔〉')ch.className='mark';
       text.append(ch);
     }
     preview.append(line);
   }
   get('tabs').querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',String(index===j)));
 }
 for(let i=0;i<6;i++){
    const button=document.createElement('button');
    button.textContent=i+1; button.addEventListener('click',()=>render(i)); get('tabs').append(button);
 }
 choice.addEventListener('change',()=>render(0));choice.value="""+json.dumps(default)+""";
 document.querySelectorAll('[data-model]').forEach(link=>link.addEventListener('click',()=>{
   choice.value=link.dataset.model;render(0);
 }));
 render(0);get('reader').hidden=false;
})();
</script>"""


def link(url,title):
    return f'<a href="{escape(url,quote=True)}">{escape(title)}</a>'


def grid(headers,rows):
    columns="".join(f"<th>{col}</th>" for col in headers)
    body="".join("<tr>"+"".join(f"<td>{x}</td>" for x in row)+"</tr>" for row in rows)
    return ('<div class="scroll" role="region" tabindex="0" aria-label="可横向滚动的实验数据">'
            f"<table><thead><tr>{columns}</tr></thead><tbody>{body}</tbody></table></div>")


def build(folder, strict):
    meta=read(folder/"statistics/summary.json")
    stats=read(folder/"statistics/assets.json")
    models=index(folder,"comparison")
    fast,top,cpu=FAST,meta["best"],meta["best_cpu"]
    smallest=models[top]
    size=int(smallest["total_bytes"])
    deploy=index(folder,"deployments")
    delivered=min(deploy.values(),key=lambda d:int(d["deployment_bytes"]))
    dirs=folder/"reports/normalized"
    overview=meta.get("overview") or smallest["url"]
    if strict:
        require(top in deploy and TRIPLE not in models and SIX in models and meta["overview"],"Missing final results")
    mirrors=""
    if (folder/"reports/round2-size.html").exists() and (folder/"reports/round2-overview.html").exists():
        mirrors=(link("reports/round2-overview.html","离线实验总表")+
                 link("reports/round2-size.html","5 MB 目标明细"))
    rows=[]
    for k,m in models.items():
        sample= "—" if k==BASE else f'<a href="#samples" data-model="{escape(k)}">看六段</a>'
        report="reports/normalized/"+k
        asset=link("archives/"+k+".brg","归档") if (folder/"archives"/(k+".brg")).is_file() else "—"
        runtime=link("runtime/"+deploy[k]["decoder_package"],"解码包") if k in deploy else ""
        proof=link(report+".json","JSON")
        if (dirs/(k+".samples.html")).exists():
            proof+=" / "+link(report+".samples.html","样例")
        if (dirs/(k+".html")).exists():
            proof+=" / "+link(report+".html","报告")
        remote=link(m["url"],m["url"].rsplit("/",1)[-1]) if m["url"] else "—"
        rows.append((f'<b>{escape(m["label"])}</b><small>{k}</small>',f'{int(m["total_bytes"]):,}',
                     f'{float(m["ratio"]):.2%}',number(m["wall_encode_MB_s"]),number(m["decode_MB_s"]),
                     sample,proof,remote,"　".join(x for x in [asset,runtime] if x)))
    weights={}
    for w in csv_rows(folder,"weights"):
        weights.setdefault(w["file"],[]).append(w)
    listed=[]
    for name,items in weights.items():
        w=items[0]
        p="weights/"+name
        train=link(w["url"],w["url"].rsplit("/",1)[-1])
        listed.append((link(p,Path(name).name),escape(w["role"]),f'{int(w["parameters"]):,}',
                       escape(w["dtype"]),f'{int(w["bytes"]):,}',train))
    with (folder/"index.html").open("w",encoding="utf-8") as f:
        f.write(f"""<!doctype html><html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>中文文本压缩 · 实验资料</title><style>{CSS}</style></head><body id="start">
<header><div><span>3,000 万汉字　/　中文维基百科</span>
<h1>把一份百科文本压到 {size/1e6:.3f} MB</h1>
<p>{escape(smallest["label"])} 的完整归档最小，恢复一次用时 {duration(smallest["decode_s"])}。
{meta["records"]} 份归并文本报告共记录 {meta["recovery_trials"]} 次完整恢复，包含同配置的重复测量。</p>
<nav><a href="article/index.html">阅读知乎草稿</a><a href="#results">对比方案</a>
<a href="#samples">原文与恢复</a><a href="#models">研究权重</a><a href="#data">语料与代码</a>
{link(smallest["url"],"最佳 SwanLab 实验")}</nav></div></header>
<main><section class="cards">
<div class="metric">归档占归并文本<b>{size/SIZE:.3%}</b><div>{size:,} / {SIZE:,} 字节</div></div>
<div class="metric">相对 zstd 22 节省<b>{float(smallest["saved_zstd"]):.2%}</b>
<div>基准为 {int(models[BASE]["total_bytes"]):,} 字节</div></div>
<div class="metric">距离 5 MB 还需缩减<b>{(size-GOAL)/1e6:.3f} MB</b><div>当前 {float(smallest["bpc"]):.4f} 位 / 字符，目标 1.0093</div></div>
</section><section class="release"><div>
<h2>命中率超过 99% 时，模型看到了什么？</h2>
<p>从第 727 个字符被猜错的书名开始，重看字节模型、隔字填空、低位提示、直接编码与在线学习。文章附真实错例、可调阈值的覆盖率演示和压缩开销明细。</p>
<p class="primary"><a href="article/index.html">阅读完整实验手记 →</a></p>
<div class="links"><a href="article/知乎草稿.md">Markdown 源稿</a><a href="statistics/实验统计.xlsx">实验统计 Excel</a>
<a href="statistics/历程.md">实验历程</a><a href="README.md">资料说明</a></div></div>
<a href="article/index.html"><img src="article/images/cover.png" alt="文章封面，归并原文、zstd 和最小归档的大小对照"></a></section>
<section id="results"><h2>同一目标下的完整结果</h2>
<p>无损范围为归并后的单文件。原标点与空白的写法已舍弃。所有结果均在同一语料上完成训练、调参与重建，并由新进程还原后逐字节复核及校验 SHA-256。</p>
<div class="links">{link(smallest["url"],"最小归档实验")}{link(models[cpu]["url"],"最小 CPU 归档")}
{link(models[fast]["url"],"快速双网络")}<a href="statistics/comparison.csv">本表 CSV</a>
<a href="statistics/all-archives.csv">全部归档报告 CSV</a><a href="statistics/swanlab.csv">SwanLab 索引</a>{mirrors}</div>
{grid(["方法与实验编号","归档 B","占比","编码 MB/s","解码 MB/s","段落对照","核验材料","SwanLab","可下载文件"],rows)}
<p class="note">编码列为实测墙钟速度，GPU 并行起点可由文件时间估计。解码含模型初始化或重建、校验和写出，启动时间单列于工作簿。MB 按十进制计。仅部分代表性归档随包提供，空白或横线表示不适用或未附。</p>
<p>若同时携带实测解码程序，所附独立包中合计最小的是 {escape(models[delivered["name"]]["label"])}，共 {int(delivered["deployment_bytes"]):,} 字节。
<a href="statistics/deployments.csv">解码程序成本</a>与<a href="statistics/outer-zstd.csv">整包再压缩结果</a>另列，运行环境另装。</p>
</section>
{sample_view(folder,models,top)}
<section id="models"><h2>研究权重</h2>
<p>研究用 SafeTensors 共 {stats["safetensors_bytes"]:,} 字节。固定权重按文件列一次，训练链接指向相关阶段，准确率以实际归档报告为准。最佳单卡版从固定初态在线重建，归档权重为 0 B。未导出末态快照。三卡版全文恢复中止，未计入排名。</p>
{grid(["文件","作用","参数量","精度","研究文件 B","训练记录"],listed)}
<div class="links"><a href="weights/README.md">模型卡与使用方法</a>
<a href="statistics/weights.csv">归档量化大小</a><a href="statistics/online-summary.csv">在线训练指标</a>
<a href="statistics/online-curves.csv">各段 loss 与 acc</a></div></section>
<section id="data"><h2>语料、源码与复现</h2>
<p>数据取自中文维基百科贡献者，使用 Wikimedia 的 20231101.zh 快照。数据包包括目标文件、14,255 项字符词表及 11,693 篇的来源和编辑历史索引。</p>
<div class="links"><a href="dataset/README.md">数据来源与许可</a><a href="dataset/provenance.json">固定分片与哈希</a>
<a href="dataset/articles.tsv">逐篇署名</a><a href="dataset/tokenizer/vocab.tsv">字符词表</a>
<a href="dataset/wiki30m.txt.zst">归并文本</a></div>
<p class="note">传输文件使用普通 zstd，和上表的压缩基准分开统计。重新发布可还原的文章内容时一并保留来源与许可说明。</p>
<div class="links"><a href="source/source.tar.xz">完整源码包</a>
<a href="source/github/publication/README.md">部署与复现实验</a>
<a href="source/github/ROUND2_RESULTS.md">结果与限制</a>
<a href="source/github/THIRD_PARTY.md">第三方组件</a>
<a href="发布前核对.md">发布前核对</a><a href="SHA256SUMS">校验清单</a></div></section>
</main><footer>本地实验资料，打开页面无需联网。外部实验链接可能需要项目权限。 <a href="#start">回到顶部</a></footer>
</body></html>""")
    print("Local experiment index,",len(rows),"comparisons,",len(listed),"research files")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("delivery",type=Path,nargs="?",default=Path("work/delivery/round2"))
    p.add_argument("--draft",action="store_true")
    a=p.parse_args()
    build(a.delivery,not a.draft)
