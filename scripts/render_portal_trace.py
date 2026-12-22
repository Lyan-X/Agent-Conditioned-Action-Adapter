"""Draw a public Stage 2 no-guard trace in world XY coordinates."""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "research/stage2/runs/stage2_execution_traces_001.jsonl.gz"
OUT = ROOT / "docs/assets/figures"

def records():
    found = {}
    with gzip.open(SOURCE, "rt", encoding="utf-8") as stream:
        for line in stream:
            d = json.loads(line)
            r = d["record"]
            if (d["run_id"] == "noguard/t1_stage1_latent" and r["initial"] == 0
                    and r["family"] == "tool"):
                found[r["descriptor"]] = r
    return [found["closer to the plate"], found["farther from the plate"]]

def render(rows, zh=False, mobile=False):
    width,height = (420,760) if mobile else (960,400)
    points = []
    for r in rows:
        for s in r["steps"]:
            points += [s["state_after"][:2], s["plate"][:2]]
            points += [p[:2] for p in s["object_positions"].values()]
    xmin=min(p[0] for p in points)-.025; xmax=max(p[0] for p in points)+.025
    ymin=min(p[1] for p in points)-.025; ymax=max(p[1] for p in points)+.025
    labels = (["近处目标","远处目标","末端轨迹","目标","其他碗","盘子","世界 XY · 米"] if zh else
              ["Near target","Far target","End effector","Target","Other bowl","Plate","World XY · metres"])
    colors = ["#2473b3","#c26013","#697b8e","#168174"]
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img"><title>Stage 2 recorded no-guard trajectories</title>',
           f'<rect width="{width}" height="{height}" fill="#fbfcfe" rx="10"/>']
    def txt(x,y,s,size=15,fill="#263545",weight=400):
        return f'<text x="{x}" y="{y}" font-family="Arial,Microsoft YaHei,sans-serif" font-size="{size}" fill="{fill}" font-weight="{weight}">{s}</text>'
    for i,r in enumerate(rows):
        x0,y0 = (14,12+i*340) if mobile else (16+i*474,12)
        panelw=392 if mobile else 452
        parts.append(txt(x0+8,y0+20,labels[i],18,weight=700))
        category=r["observed_failure_category"]
        category_zh={"no_target_approach":"未接近目标","transport_without_release":"运输后未释放"}
        label=category_zh.get(category,category) if zh else category.replace("_"," ")
        parts.append(txt(x0+8,y0+42,label,13,"#526171"))
        pw,ph=panelw-30,256
        scale=min(pw/(xmax-xmin),ph/(ymax-ymin))
        left=x0+15+(pw-(xmax-xmin)*scale)/2
        top=y0+53+(ph-(ymax-ymin)*scale)/2
        def xy(p):return left+(p[0]-xmin)*scale,top+(ymax-p[1])*scale
        def poly(pts,color,w,dash=""):
            s=" ".join("%.2f,%.2f"%xy(p) for p in pts)
            return f'<polyline points="{s}" fill="none" stroke="{color}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" {dash}/>'
        def circle(p,rad,col,fill="white"):
            x,y=xy(p);return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{rad}" fill="{fill}" stroke="{col}" stroke-width="2"/>'
        parts.append(f'<rect x="{x0+5}" y="{y0+49}" width="{panelw}" height="{ph+7}" rx="5" fill="#f1f5f8" stroke="#d8e1e9"/>')
        for j in range(1,4):
            y=y0+49+j*ph/4
            parts.append(f'<path d="M{x0+5} {y}h{panelw}" stroke="#dce5ec" stroke-width="1"/>')
            x=x0+5+j*panelw/4
            parts.append(f'<path d="M{x} {y0+49}v{ph}" stroke="#dce5ec" stroke-width="1"/>')
        steps=r["steps"]; target=r["target_name"]; first=steps[0]
        other=next(k for k in first["object_positions"] if k!=target)
        eef=[s["state_after"][:2] for s in steps]
        tp=[s["object_positions"][target][:2] for s in steps]
        op=[s["object_positions"][other][:2] for s in steps]
        parts.append(poly(tp,colors[1],3))
        parts.append(poly(op,colors[2],2,'stroke-dasharray="5 4"'))
        parts.append(poly(eef,colors[0],3))
        parts.extend([circle(eef[0],4,colors[0]),circle(eef[-1],4,colors[0],colors[0]),
                      circle(tp[0],6,colors[1]),circle(op[0],6,colors[2]),
                      circle(first["plate"],9,colors[3])])
        parts.append(txt(x0+8,y0+327,labels[6],13,"#526171"))
        bar=min(0.1*scale,100)
        parts.append(f'<path d="M{x0+panelw-bar} {y0+321}h{bar}" stroke="#526171" stroke-width="2"/>')
        parts.append(txt(x0+panelw-bar,y0+339,"%.2f m"%(bar/scale),12,"#526171"))
    y=710 if mobile else 355
    for i in range(4):
        x=(16+(i%2)*196) if mobile else (25+i*235)
        yy=y+(i//2)*24 if mobile else y
        parts.append(f'<path d="M{x} {yy-5}h20" stroke="{colors[i]}" stroke-width="4"/>')
        parts.append(txt(x+26,yy,labels[i+2],14))
    parts.append("</svg>")
    return "".join(parts)

def main():
    rows=records()
    for zh in (False,True):
        for mobile in (False,True):
            name="portal-execution"+("-zh" if zh else "")+("-mobile" if mobile else "")+".svg"
            (OUT/name).write_text(render(rows,zh,mobile),encoding="utf-8")
    print("Rendered recorded no-guard trajectories for Task 1, initial 0, tool pair")

if __name__=="__main__":
    main()
