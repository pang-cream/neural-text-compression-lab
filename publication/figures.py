"""Generate the article PNGs from delivery CSVs with Pillow and Noto Sans CJK SC."""
import argparse
import csv
from functools import lru_cache
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from publication.collect import (BASE, CHARS, EXACT, FAST, FIXED, OLD, PROFILES, SINGLE,
                                 TRIPLE, SIZE, read, require)

INK, MUTED, GRID, BG = "#122D41", "#496477", "#D6E1E6", "#F6F9FA"
TEAL, BLUE, GOLD, GRAY = "#007F78", "#2859A4", "#D76124", "#75899B"
FOREST, RED, MINT = "#12665E", "#B33A34", "#DBF1EC"
WIDTH = 1680
SCALE = 2


def csv_rows(folder, name):
    with (folder/"statistics"/(name+".csv")).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def number(x):
    if isinstance(x, str):
        x = float(x)
    return f"{x:.2f}" if x >= 1 else f"{x:.4f}" if x>=.01 else f"{x:.5f}"


def distinct(items, available):
    return list(dict.fromkeys(k for k in items if k in available))


class Canvas:
    def __init__(self, fonts, h=1020, bg=BG):
        self.fonts, self.h = fonts, h
        self.pic = Image.new("RGB",(WIDTH*SCALE,h*SCALE),bg)
        self.draw = ImageDraw.Draw(self.pic)

    @lru_cache(maxsize=64)
    def font(self,n,bold):
        return ImageFont.truetype(str(self.fonts/("Bold.otf" if bold else "Regular.otf")),round(n*SCALE))

    def text(self,x,y,txt,n=31,col=INK,bold=False,anchor="lm",limit=None):
        label=str(txt)
        font=self.font(n,bold)
        if limit:
            while self.draw.textlength(label,font=font) > SCALE*limit and n>19:
                n-=1
                font=self.font(n,bold)
            require(self.draw.textlength(label,font=font)<=SCALE*limit+1, label)
        self.draw.text((x*SCALE,y*SCALE),label,font=font,fill=col,anchor=anchor)

    def line(self,pts,col=GRID,width=2):
        self.draw.line([(round(x*SCALE),round(y*SCALE)) for x,y in pts],fill=col,width=round(width*SCALE),joint="curve")

    def rect(self,l,t,r,b,col,rad=0):
        self.draw.rounded_rectangle(tuple(round(v*SCALE) for v in (l,t,r,b)),radius=round(rad*SCALE),fill=col)

    def dot(self,x,y,r,col):
        self.draw.ellipse(tuple(round(t*SCALE) for t in (x-r,y-r,x+r,y+r)),fill=col)

    def header(self,i,title,subtitle):
        self.rect(0,0,WIDTH,9,TEAL)
        self.text(72,57,"中文文本压缩实验     /     3,000 万汉字",25,TEAL,True)
        self.text(WIDTH-72,57,f"图  {i:02d}",26,MUTED,True,"rm")
        self.text(70,137,title,54,INK,True,limit=1540)
        self.text(73,209,subtitle,29,MUTED,limit=1532)

    def note(self,message):
        self.line([(72,self.h-88),(WIDTH-72,self.h-88)])
        self.text(72,self.h-50,message,25,MUTED,limit=1534)

    def save(self,folder,stem):
        self.pic.resize((WIDTH,self.h),Image.Resampling.LANCZOS).save(folder/(stem+".png"),optimize=True)
        self.pic.close()
        self.font.cache_clear()


def storage(fonts,dest,rows,top,cpu):
    keys=distinct([EXACT,BASE,FAST,FIXED,OLD,cpu,SINGLE,top],rows)
    keys.sort(key=lambda k:int(rows[k]["total_bytes"]),reverse=True)
    h=454+len(keys)*87
    c=Canvas(fonts,h)
    c.header(1,"同一份文本，打包后需要多大？",
             "共同输入为 99.72 MB 的归并文本。条形长度计入恢复所需的全部语料数据，单位为 MB。")
    for x,clr,name in [(74,TEAL,"主码流或提示"),(365,BLUE,"归档权重"),(586,GOLD,"字形与纠错"),(850,GRAY,"索引、词表与文件头")]:
        c.rect(x,267,x+28,295,clr,3)
        c.text(x+43,280,name,27,INK)
    x0,x1=442,1456
    x=lambda b:x0+(x1-x0)*b/70e6
    end=330+87*len(keys)
    for tick in range(0,71,10):
        pos=x(tick*1e6)
        c.line([(pos,325),(pos,end-4)],GRID,1.5)
        c.text(pos,end+16,tick,23,MUTED,False,"mm")
    for i,k in enumerate(keys):
        row=rows[k]
        y=363+i*87
        c.text(x0-28,y,row["label"],31,TEAL if k==top else INK,k==top,"rm",350)
        b=0
        for field,clr in (("main",TEAL),("weights",BLUE),("extra",GOLD),("other",GRAY)):
            q=int(row[field])
            if q:
                c.rect(x(b),y-23,x(b+q),y+23,clr)
            b+=q
        require(b==int(row["total_bytes"]),k)
        c.text(x(b)+21,y,f"{b/1e6:.3f}",31,FOREST if k==top else INK,True)
    for y in range(321,end,18):
        c.line([(x(5e6),y),(x(5e6),y+9)],RED,3)
    c.text(1595,278,"红虚线为 5 MB 目标",25,RED,True,"rm")
    c.note("每 MB 为 1,000,000 字节。在线模型从固定初态重建。通用解码程序和可选的研究快照另计。")
    c.save(dest,"01-archive-size")


def curves(c,box,rows,series,limits,ticks,xfmt,yfmt,xlabel,ylabel,points=True,logx=False):
    l,t,r,b=box
    a,z,u,v=limits
    xt,yt=ticks
    x=lambda val:l+(r-l)*(math.log(val/a)/math.log(z/a) if logx else (val-a)/(z-a))
    y=lambda val:b-(b-t)*(val-u)/(v-u)
    for tick in yt:
        c.line([(l,y(tick)),(r,y(tick))])
        c.text(l-17,y(tick),yfmt(tick),24,MUTED,False,"rm")
    for tick in xt:
        c.text(x(tick),b+29,xfmt(tick),23,MUTED,False,"mm")
    c.text(l,t-48,ylabel,28,INK,True,limit=r-l+20)
    c.text((r+l)/2,b+78,xlabel,25,MUTED,False,"mm")
    for key,clr in series:
        path=[(x(xx),y(yy)) for xx,yy in rows[key]]
        require(path and min(p[1] for p in path)>t-2 and max(p[1] for p in path)<b+2, key)
        c.line(path,clr,5)
        if points:
            for px,py in path:
                c.dot(px,py,8,clr)
                c.dot(px,py,3,"white")
    return x,y


def progress(fonts,dest,folder):
    c=Canvas(fonts,1010)
    c.header(2,"多训几轮，能多猜对多少字？",
             "两图都只统计需要补出的字符。左图固定模型和阈值，右图比较相同批量下的五种模型。")
    c.rect(54,265,816,883,"white",22)
    c.rect(852,265,1626,883,"white",22)
    char=csv_rows(folder,"character-anchors")
    left=[(int(r["epoch"]),float(r["all_acc"])*100) for r in char if r["model"]=="h64-l1-bi"]
    x,y=curves(c,(153,390,751,729),{"bi":left},[("bi",TEAL)],(1,1000,0,25),
               ([1,5,10,50,100,500,1000],range(0,26,5)),str,lambda a:f"{a}%",
               "轮次（对数轴）","原文目录  ·  H64 双向 LSTM，阈值 0.10",logx=True)
    c.text(x(50)-8,y(dict(left)[50])+47,"21.73%",26,TEAL,True,"mm")
    c.text(x(1000)+10,y(dict(left)[1000])+51,"22.48%",26,TEAL,True,"rm")
    c.text(435,848,"未输出的位置也计为未命中",24,MUTED,False,"mm")
    colors={"BiLSTM":TEAL,"扩张卷积":"#977146","残差 MLP":GOLD,
            "Transformer":BLUE,"条件头 Transformer":"#8353A5"}
    arch=csv_rows(folder,"architectures")
    right={key:[(int(r["epoch"]),float(r["full_acc"])*100) for r in arch
                if r["group"]=="parallel-models" and r["model"]==key] for key in colors}
    curves(c,(948,390,1549,668),right,colors.items(),(1,50,0,45),
           ([1,5,15,30,50],range(0,41,10)),str,lambda a:f"{a}%",
           "轮次","归并文本  ·  全输出，batch 512")
    for (x,y),(key,clr) in zip([(907,798),(1114,798),(1340,798),(907,850),(1244,850)],colors.items(),strict=True):
        c.dot(x,y,8,clr)
        c.text(x+18,y,key,23,clr,True)
    c.note("两张图的输入、阈值和训练配置不同。右图的 50 轮结果中，条件头 Transformer 为 40.15%，BiLSTM 为 39.77%。")
    c.save(dest,"02-training")


def collision(fonts,dest,folder,rows):
    data=csv_rows(folder,"samples")
    sample=next(s for s in data if s["name"]==FIXED and "癸辛雜識" in s["original"] and "癸鋪雜識" in s["predicted"])
    with (folder/"dataset/tokenizer/vocab.tsv").open(encoding="utf-8") as stream:
        vocab=list(csv.DictReader(stream,delimiter="\t",quoting=csv.QUOTE_NONE))
    require(vocab[1488]["character"]=="辛" and vocab[3536]["character"]=="鋪","Example ID mismatch")
    prior=sum(int(t["count"]) for t in vocab[:2048])/CHARS
    c=Canvas(fonts,1080)
    c.header(3,"猜对 99.46% 时，模型已经知道了什么？",
             "以归并文本第 727 个字符为例。频率词表中，两个不同的字符共享同一个低 11 位提示。")
    for j,(ch,index,clr) in enumerate([("辛",1488,TEAL),("鋪",3536,BLUE)]):
        x=72+798*j
        c.rect(x,266,x+736,492,"white",20)
        c.text(x+91,366,ch,88,clr,True,"mm")
        c.text(x+197,330,f"ID  {index:,}   =   {index//2048} × 2,048  +  1,488",34,INK,True,limit=510)
        c.text(x+198,403,f"高位为 {index//2048}",32,clr,True)
        c.rect(x+393,368,x+702,446,MINT,11)
        c.text(x+546,405,"低 11 位为 1,488",29,FOREST,True,"mm")
    c.rect(72,532,1608,852,INK,20)
    for i,(label,key) in enumerate([("归并目标","original"),("BiLSTM 预测","predicted"),("解码恢复","restored")]):
        s=sample[key].replace("〈分隔〉","｜")
        j=726-int(sample["offset"])
        require(s[j]==("鋪" if i==1 else "辛"),"Position mismatch")
        txt=s[j-11:j+11]
        y=593+93*i
        c.text(119,y,label,30,"#BFD5DB",True)
        for t,ch in enumerate(txt):
            hl=t==11
            x=443+t*50
            if hl:
                c.rect(x-22,y-29,x+23,y+34,GOLD if i==1 else TEAL,6)
            c.text(x,y,ch,36,"white" if ch!="｜" else "#8AABBC",hl,"mm")
    row=rows[FIXED]
    c.text(80,920,f"仅选同组最高频字符就有 {prior:.2%} 命中率。低位提示流占这份归档的 {int(row['main'])/int(row['total_bytes']):.2%}。",34,INK,True,limit=1518)
    c.note("示例来自中文维基百科《数学》。竖线表示 U+001E。样例按错误位置选取，整体指标根据全文计算。")
    c.save(dest,"03-low-bits")


def tradeoff(fonts,dest,rows,top,cpu):
    keys=distinct([BASE,FAST,EXACT,FIXED,OLD,cpu,SINGLE,top],rows)
    keys.sort(key=lambda k:-float(rows[k]["decode_MB_s"]))
    h=465+len(keys)*86
    c=Canvas(fonts,h)
    c.header(4,"小归档需要付出多少解码时间？",
          "各版本均在新进程中完整恢复同一文件。横轴使用对数刻度，向右一大格表示吞吐提高十倍。")
    a,b=423,1124
    x=lambda rate:a+(b-a)*(math.log10(rate)+4)/7
    end=314+len(keys)*86
    for t in range(-4,4):
        pos=x(10**t)
        c.line([(pos,306),(pos,end)],GRID,2)
        c.text(pos,end+28,f"{10**t:g}",22,MUTED,False,"mm")
    c.text(70,271,"方法",26,MUTED,True)
    c.text((a+b)/2,271,"完整解码吞吐（MB/s）",26,MUTED,True,"mm")
    for xx,title in [(1328,"MB/s"),(1598,"恢复时长")]:
        c.text(xx,271,title,26,MUTED,True,"rm")
    for i,k in enumerate(keys):
        r=rows[k]
        v=float(r["decode_MB_s"])
        sec=float(r["decode_s"])
        require(1e-4<=v<=1e3,k)
        time=f"{sec:.2f} 秒" if sec<60 else f"{sec/60:.1f} 分钟" if sec<3600 else f"{sec/3600:.2f} 小时"
        y=350+i*86
        color=TEAL if k==top else BLUE if k in (BASE,FAST) else GRAY
        c.text(73,y,r["label"],30,TEAL if k==top else INK,k==top,limit=323)
        c.line([(a,y),(x(v),y)],color,8)
        c.dot(x(v),y,12,color)
        c.text(1331,y,number(v),31,INK,True,"rm")
        c.text(1600,y,time,30,INK,False,"rm")
    c.note("计入读档、模型初始化或重建、还原、内部校验与写出。硬件和并发负载不同。启动 Python 与外部逐字节比较另计。")
    c.save(dest,"04-decode-speed")


def online(fonts,dest,folder):
    points=csv_rows(folder,"online-curves")
    if not all(any(s["name"]==k for s in points) for k in PROFILES):
        return
    c=Canvas(fonts,1050)
    c.header(5,"解一段，学一段，预测会变好吗？",
             "三路 Transformer 都只从已恢复的历史更新。按连续 5 块聚合新符号，末组按实际长度计。")
    colors=[TEAL, BLUE, GOLD]
    for i,(pt,label) in enumerate(zip((98,642,1110),
        ("4090   ·   16 层   ·   回放 14 块","A5000   ·   10 层   ·   回放 6 块","A5000   ·   12 层   ·   回放 12 块"))):
        c.dot(pt,290,10,colors[i])
        c.text(pt+26,290,label,27,colors[i],True)
    for i,(field,title) in enumerate([("loss","平均负对数似然（nats / 新符号）"),("accuracy","下一符号首选命中率")]):
        values={}
        for k in PROFILES:
            arr=[s for s in points if s["name"]==k]
            current=[]
            for left in range(0,len(arr),5):
                g=arr[left:left+5]
                n=sum(int(s["count"]) for s in g)
                score=sum(int(s["count"])*float(s[field]) for s in g)/n
                current.append((int(g[-1]["symbols"])/1e6,score*(100 if i else 1)))
            values[k]=current
        scale=.5 if not i else 5
        flat=[y for vals in values.values() for _,y in vals]
        u=scale*math.floor(min(flat)/scale)
        v=scale*math.ceil(max(flat)/scale)
        step=scale*(2 if (v-u)/scale>6 else 1)
        left=160+i*787
        curves(c,(left,450,left+598,790),values,list(zip(PROFILES,colors)),
               (0,40,u,v),([0,10,20,30,40],[u+n*step for n in range(1+int((v-u)/step))]),str,
               (lambda y:f"{y:.0f}%") if i else (lambda y:f"{y:.1f}"),
               "累计新符号（百万）",title,False)
    c.note("同一语料，无独立留出集。损失按量化后的编码概率计算。第 3 路使用另一套字符编号。回放训练样本未重复计入。")
    c.save(dest,"05-online")


def cover(fonts,dest,rows,top):
    c=Canvas(fonts,945,INK)
    c.rect(80,88,439,162,TEAL,10)
    c.text(259,119,"中文文本压缩实验",34,"white",True,"mm")
    c.text(78,274,"把 3,000 万汉字交给神经网络",76,"white",True,limit=1510)
    c.text(80,415,"命中率超过 99%，为什么还压不进 5 MB？",63,"#C2EBE5",True,limit=1515)
    for i,(key,label,clr) in enumerate([(None,"归并后文本","#7794AA"),(BASE,"zstd 22","#7AA4DF"),(top,"最小归档","#4FC5B5")]):
        n=SIZE if key is None else int(rows[key]["total_bytes"])
        y=589+i*98
        c.text(86,y,label,34,"#E2F0F5",True)
        end=368+1020*n/SIZE
        c.rect(368,y-20,end,y+25,clr,4)
        c.text(end+26,y,f"{n/1e6:.2f} MB",35,"white",True)
    c.text(84,887,"99% 为给定提示后的命中率。完整归档已逐字节校验。",26,"#A8C6D5")
    c.save(dest,"cover")


def render(folder,fonts):
    dest=folder/"article/images"
    dest.mkdir(parents=True,exist_ok=True)
    meta=read(folder/"statistics/summary.json")
    rows={r["name"]:r for r in csv_rows(folder,"comparison")}
    top,cpu=meta["best"],meta["best_cpu"]
    storage(fonts,dest,rows,top,cpu)
    progress(fonts,dest,folder)
    collision(fonts,dest,folder,rows)
    tradeoff(fonts,dest,rows,top,cpu)
    online(fonts,dest,folder)
    cover(fonts,dest,rows,top)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("delivery",type=Path,nargs="?",default=Path("work/delivery/round2"))
    p.add_argument("--fonts",type=Path,default=Path("work/build/publication/fonts"))
    args=p.parse_args()
    render(args.delivery,args.fonts)
