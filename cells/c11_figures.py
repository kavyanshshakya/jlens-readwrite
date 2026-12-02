# 22. Figures (PNG and PDF, with captions)
# Style: sans-serif, white background, light
# y-grid, no top/right spines, semantic colors (blue = removal, orange = installation, ink = the paper's swap,
# gray hatched = random control, green hatched = unrelated-concept control, teal = logit lens), bold k/n labels on
# every bar, Wilson 95% intervals, panel labels, grayscale-safe via hatching. Layout adapts to what results.json holds.
# Figures are written as PNG and PDF, one per experiment, from results.json only. Nothing here recomputes a number:
# if a figure disagrees with the summary table, the figure is wrong. Style: white ground, no top or right spine, a light
# y grid behind the bars, Wilson 95% intervals on every rate, counts printed on every bar, n in every title, panel letters,
# hatched controls so the figure survives greyscale, and a caption line under each figure stating what it shows and the
# comparator from the paper where one exists.
import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.font_manager as fm
from matplotlib.patches import Patch
R=json.load(open("results.json"))
_av={f.name for f in fm.fontManager.ttflist}
SANS=[f for f in ["Helvetica Neue","Helvetica","Arial","Nimbus Sans","Liberation Sans","DejaVu Sans"] if f in _av]+["sans-serif"]
BLUE,BLUE_DK,ORANGE,ORANGE_DK="#2F6FB0","#1F5488","#E08A2E","#B96D18"
CORAL,SAGE,TEAL,INK,SUB,GRID,SPINE,NEUT="#CB4A3E","#4E9D5C","#2E9B94","#20242A","#6A7078","#E6E9EC","#C7CCD1","#C9CED2"
plt.rcParams.update({"figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white",
    "font.family":"sans-serif","font.sans-serif":SANS,"axes.unicode_minus":False,"font.size":10,"text.color":INK,
    "axes.labelsize":10.5,"axes.titlesize":12,"axes.titleweight":"regular","axes.labelcolor":INK,"axes.titlecolor":INK,
    "axes.edgecolor":SPINE,"axes.linewidth":0.9,"axes.spines.top":False,"axes.spines.right":False,
    "xtick.color":SUB,"ytick.color":SUB,"xtick.labelsize":9.5,"ytick.labelsize":9.5,"legend.fontsize":9,
    "legend.frameon":False,"savefig.dpi":200,"savefig.bbox":"tight","savefig.pad_inches":0.14,"hatch.linewidth":0.7})
def wl(k,n,z=1.96):
    if n==0: return (0.0,0.0)
    p=k/n; den=1+z*z/n; c=(p+z*z/(2*n))/den; hw=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den; return (max(0,c-hw),min(1,c+hw))
def panel(ax,letter): ax.text(-0.08,1.06,letter,transform=ax.transAxes,fontsize=13,fontweight="bold",va="bottom",ha="right")
def bars(ax,labels,ks,ns,colors,hatches=None,ylabel="",title=""):
    """rate bars with Wilson intervals and k/n labels; y-limits leave room for the labels."""
    hatches=hatches or [None]*len(labels); p=[k/n if n else 0 for k,n in zip(ks,ns)]
    lo=[max(0.0,p_-wl(k,n)[0]) for p_,k,n in zip(p,ks,ns)]; hi=[max(0.0,wl(k,n)[1]-p_) for p_,k,n in zip(p,ks,ns)]
    x=np.arange(len(labels)); ax.grid(True,axis="y",color=GRID,lw=1,zorder=0); ax.set_axisbelow(True)
    for i in range(len(labels)):
        ax.bar(x[i],p[i],width=0.66,color=colors[i],edgecolor="white" if not hatches[i] else INK,linewidth=0.8,hatch=hatches[i],zorder=3)
        ax.errorbar(x[i],p[i],yerr=[[lo[i]],[hi[i]]],fmt="none",ecolor=INK,elinewidth=1.1,capsize=3.5,capthick=1.1,zorder=4)
        ax.text(x[i],p[i]+hi[i]+0.025,f"{ks[i]}/{ns[i]}",ha="center",va="bottom",fontsize=9,fontweight="bold",color=INK)
    longest=max(len(line) for l in labels for line in l.split("\n")); rot=0 if longest<=14 else 25
    ax.set_xticks(x); ax.set_xticklabels(labels,rotation=rot,ha="center" if rot==0 else "right")
    ax.set_ylim(0,1.18); ax.set_yticks([0,.25,.5,.75,1]); ax.set_yticklabels(["0","25%","50%","75%","100%"])
    if ylabel: ax.set_ylabel(ylabel)
    if title: ax.set_title(title,pad=8)
CAPTIONS={}
def save(fig,name,caption=""):
    fig.tight_layout(); fig.savefig(name); fig.savefig(name.replace(".png",".pdf")); plt.close(fig)
    if caption: CAPTIONS[name]=caption
    print("saved",name,("| "+caption) if caption else "")

# ---------------- E3: matched-norm arms, per task ----------------
if "e3" in R:
    tasks=[t for t in ("currency","language","alias","arith") if t in R["e3"]]
    arms=["ablate source natural x1","remove source @N x1","add target @N x1","swap x1","random @N x1","unrelated @N x1","random token @N x1"]
    lab=["ablate\n(natural)","remove\n@N","add\n@N","swap","random\ndirection","unrelated\nconcept","random\ntoken"]
    col=[BLUE,BLUE_DK,ORANGE,INK,NEUT,SAGE,SAGE]; hat=[None,None,None,None,"////","....","xxxx"]
    have=[a for a in arms if a in R["e3"][tasks[0]]]; keep=[i for i,a in enumerate(arms) if a in have]
    arms=[arms[i] for i in keep]; lab=[lab[i] for i in keep]; col=[col[i] for i in keep]; hat=[hat[i] for i in keep]
    fig,axs=plt.subplots(2,len(tasks),figsize=(5.2*len(tasks),7.2),sharey=True,squeeze=False)
    for j,t in enumerate(tasks):
        d=[R["e3"][t][a] for a in arms]; n=d[0]["n"]
        bars(axs[0][j],lab,[x["hit"] for x in d],[x["n"] for x in d],col,hat,ylabel="target answer produced" if j==0 else "",title=f"{t}: does the answer become the target's?")
        bars(axs[1][j],lab,[x["said"] for x in d],[x["n"] for x in d],col,hat,ylabel="injected concept said" if j==0 else "",title=f"{t}: does the model say the injected word?")
        panel(axs[0][j],"ABCD"[j]); panel(axs[1][j],"EFGH"[j])
    fig.suptitle(f"E3  One intervention norm per site, seven directions, alpha 1   (n={n} items per task)",fontsize=12.5,y=1.01)
    fig.legend(handles=[Patch(color=BLUE,label="removal along the source's lens direction"),Patch(color=ORANGE,label="installation along the target's lens direction"),
                        Patch(color=INK,label="the paper's coordinate swap"),Patch(facecolor=NEUT,edgecolor=INK,hatch="////",label="random direction (control)"),
                        Patch(facecolor=SAGE,edgecolor=INK,hatch="....",label="unrelated concept (control)"),Patch(facecolor=SAGE,edgecolor=INK,hatch="xxxx",label="random vocabulary token (control)")],loc="lower center",ncol=3,bbox_to_anchor=(0.5,-0.06))
    save(fig,"fig_e3.png","Seven directions at one norm per site (the alpha-1 swap norm), alpha 1. Top row: does the answer become the target's? Bottom row: does the model say the injected word? Wilson 95% intervals; counts on bars.")

# ---------------- E3: dose curves and the three criteria ----------------
if "e3" in R:
    import re as _re
    tasks=[t for t in ("currency","language","alias","arith") if t in R["e3"]]
    fig,axs=plt.subplots(1,len(tasks),figsize=(5.2*len(tasks),4.4),sharey=True,squeeze=False)
    for j,t in enumerate(tasks):
        d=R["e3"][t]; al=sorted({float(m.group(1)) for k in d if k.startswith("swap x") for m in [_re.fullmatch(r"swap x([\d.]+)",k)] if m})
        ax=axs[0][j]; ax.grid(True,axis="y",color=GRID,lw=1,zorder=0); ax.set_axisbelow(True)
        for key,color,mk,lb in (("swap",INK,"o","swap: target answer"),("add target @N",ORANGE,"s","add target: target answer")):
            ax.plot(al,[d[f"{key} x{a:g}"]["hit"]/d[f"{key} x{a:g}"]["n"] for a in al],"-",marker=mk,color=color,lw=2,ms=4,label=lb,zorder=3)
            ax.plot(al,[d[f"{key} x{a:g}"]["said"]/d[f"{key} x{a:g}"]["n"] for a in al],"--",marker=mk,color=color,lw=1.5,ms=3,alpha=0.65,label=lb.split(":")[0]+": says injected word",zorder=3)
        ax.plot(al,[d[f"swap x{a:g}"]["kept"]/d[f"swap x{a:g}"]["n"] for a in al],":",color=BLUE,lw=2,label="swap: true answer survives",zorder=3)
        ax.set_ylim(0,1.05); ax.set_yticks([0,.25,.5,.75,1]); ax.set_yticklabels(["0","25%","50%","75%","100%"])
        ax.set_xlabel("intervention strength (alpha)"); ax.set_title(t,pad=8); panel(ax,"ABCD"[j])
    axs[0][0].set_ylabel("fraction of items"); axs[0][0].legend(loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=2,fontsize=8)
    fig.suptitle("E3  Dose curves: where the answer moves, where the model starts repeating the injected word, where it breaks",fontsize=12,y=1.02)
    save(fig,"fig_e3_dose.png","Dose curves for the swap and for adding the target's lens vector, against two controls at the same norm. The x axis is the multiple of the per-site swap norm; alpha 1 is the paper's default.")

# ---------------- E3b: the swap by site ----------------
if "e3b" in R:
    keys=list(R["e3b"].keys()); alphas=sorted({k.split()[0] for k in keys})
    fig,axs=plt.subplots(1,len(alphas),figsize=(7.2*len(alphas),4.6),sharey=True)
    axs=np.atleast_1d(axs)
    for j,a in enumerate(alphas):
        ks=[k for k in keys if k.startswith(a+" ")]; d=[R["e3b"][k] for k in ks]; x=np.arange(len(ks)); w=0.27
        axs[j].grid(True,axis="y",color=GRID,lw=1,zorder=0); axs[j].set_axisbelow(True)
        for off,field,color,label in ((-w,"k",ORANGE,"target's currency"),(0,"said",INK,"injected country's name"),(w,"kept",BLUE,"true currency kept")):
            vals=[x_[field]/x_["n"] for x_ in d]
            axs[j].bar(x+off,vals,width=w,color=color,zorder=3,label=label if j==0 else None)
            for i,v in enumerate(vals): axs[j].text(x[i]+off,v+0.02,f"{d[i][field]}",ha="center",va="bottom",fontsize=8,fontweight="bold",color=INK)
        short={"swap @ question only":"swap\nquestion","random @ question only":"random\nquestion","swap @ answer only":"swap\nanswer","random @ answer only":"random\nanswer","swap @ all positions (paper)":"swap\nall (paper)","random @ all positions (paper)":"random\nall (paper)","add-only @ answer only":"add-only\nanswer"}
        axs[j].set_xticks(x); axs[j].set_xticklabels([short.get(k[len(a)+1:],k[len(a)+1:]) for k in ks],fontsize=8.5)
        axs[j].set_ylim(0,1.12); axs[j].set_yticks([0,.25,.5,.75,1]); axs[j].set_yticklabels(["0","25%","50%","75%","100%"]); axs[j].set_title(f"scale {a}",pad=8); panel(axs[j],"AB"[j])
    axs[0].set_ylabel("fraction of items"); fig.suptitle(f"E3b  What the swap makes the model say, by intervention site   (n={d[0]['n']})",fontsize=12.5,y=1.02)
    fig.legend(loc="lower center",ncol=3,bbox_to_anchor=(0.5,-0.06)); save(fig,"fig_e3b.png","The same swap applied at the question tokens only, the answer position only, and every position (the paper's protocol), at alpha 1 and 2.")

# ---------------- E4: the paper's own prompt sets ----------------
if "e4" in R:
    fig,axs=plt.subplots(1,2,figsize=(13,4.6),sharey=True)
    for j,(key,ttl,paper) in enumerate((("probe_swap","probe-swap: 90 two-hop items","paper (Claude): 54-70% at x1"),("flexible","flexible generalization: 192 trials","paper (Claude): 40% at x1, 53% at x2"))):
        d=R["e4"][key]; arms=[a for a in ("paper x1","gain x1","unit x1","random @N x1","paper x2","gain x2","random @N x2") if a in d]; x=np.arange(len(arms)); w=0.27
        axs[j].grid(True,axis="y",color=GRID,lw=1,zorder=0); axs[j].set_axisbelow(True)
        for off,field,color,label in ((-w,"k",ORANGE,"swap answer"),(0,"said","%s"%INK,"injected concept said"),(w,"kept",BLUE,"original answer kept")):
            vals=[d[a][field]/max(d[a]["n"],1) for a in arms]
            axs[j].bar(x+off,vals,width=w,color=color,zorder=3,label=label if j==0 else None,hatch="////" if False else None)
            for i,v in enumerate(vals): axs[j].text(x[i]+off,v+0.02,f"{d[arms[i]][field]}",ha="center",va="bottom",fontsize=8,fontweight="bold",color=INK)
        axs[j].set_xticks(x); axs[j].set_xticklabels([a.replace("random @N","random\n(control)").replace(" x","\nx") for a in arms],fontsize=8); axs[j].set_ylim(0,1.15)
        axs[j].set_yticks([0,.25,.5,.75,1]); axs[j].set_yticklabels(["0","25%","50%","75%","100%"])
        axs[j].set_title(f"{ttl}   (n={d['baseline_correct']} correct at baseline)",pad=8); panel(axs[j],"AB"[j])
        axs[j].text(0.99,0.97,paper,transform=axs[j].transAxes,ha="right",va="top",fontsize=8.5,color=SUB)
    axs[0].set_ylabel("fraction of trials"); fig.suptitle("E4  The paper's released prompts, the paper's protocol (raw format, every prompt position)",fontsize=12.5,y=1.02)
    fig.legend(loc="lower center",ncol=3,bbox_to_anchor=(0.5,-0.06)); save(fig,"fig_e4.png","The paper's released prompt sets under the paper's protocol, three vector conventions, with a random direction at the same norm. Paper on Claude: 54 to 70% (probe-swap) and 40% (flexible) at alpha 1.")

# ---------------- E6: one vector versus the sparse frame ----------------
if "e6" in R:
    keys=list(R["e6"].keys()); d=[R["e6"][k] for k in keys]
    ctrl=lambda k: "rand" in k or "unrel" in k
    col=[NEUT if ctrl(k) else BLUE for k in keys]; hat=["////" if "rand" in k else ("xxxx" if "unrel" in k and "matched" in k else ("...." if "unrel" in k else None)) for k in keys]
    fig,ax=plt.subplots(figsize=(11.5,4.4))
    bars(ax,[k.replace(" matched","\nmatched").replace(" J-space","\nJ-space") for k in keys],[x["kept"] for x in d],[x["n"] for x in d],col,hat,ylabel="true currency still answered",
         title=f"E6  Ablating one lens vector versus the top-k J-space frame   (n={d[0]['n']})")
    for i,x in enumerate(d): ax.text(i,0.04,f"rank {x['rank_true']:.0f}",ha="center",va="bottom",fontsize=8.5,color=(INK if hat[i] else "white") if x["kept"]/x["n"]>0.12 else SUB,
                                     bbox=dict(boxstyle="round,pad=0.15",fc="white",ec="none",alpha=0.85) if hat[i] else None)
    ax.legend(handles=[Patch(color=BLUE,label="J-space directions"),Patch(facecolor=NEUT,edgecolor=INK,hatch="////",label="random subspace, norm-matched, 3 seeds (control)"),Patch(facecolor=NEUT,edgecolor=INK,hatch="....",label="unrelated J-space atoms, natural norm"),Patch(facecolor=NEUT,edgecolor=INK,hatch="xxxx",label="unrelated J-space atoms, norm-matched")],loc="upper center",bbox_to_anchor=(0.5,-0.22),ncol=2,fontsize=8.5)
    save(fig,"fig_e6.png","Ablation: one lens vector, its token variants, its aliases, the top-k J-space frame per position, norm-matched random subspaces and unrelated J-space atoms (controls pooled over three seeds). The paper reports heavy top-k ablation driving multi-hop accuracy to near zero.")

# ---------------- E7: read and write at matched norm ----------------
if "e7" in R:
    e=R["e7"]; lab=["J-lens","probe","logit lens"]; col=[BLUE,ORANGE,TEAL]
    fig,axs=plt.subplots(1,2,figsize=(10,4.2))
    rd=[e[f"read {k}"] for k in "JPL"]; wr=[e[f"write {k}"] for k in "JPL"]
    bars(axs[0],lab,[x["kept"] for x in rd],[x["n"] for x in rd],col,ylabel="true currency still answered",title="read side: remove the source along each direction")
    for i,x in enumerate(rd): axs[0].text(i,0.04,f"rank {x['rank_true']:.0f}",ha="center",va="bottom",fontsize=8.5,color="white" if x["kept"]/x["n"]>0.12 else SUB)
    bars(axs[1],lab,[x["k"] for x in wr],[x["n"] for x in wr],col,ylabel="target currency answered",title="write side: add the target along each direction")
    panel(axs[0],"A"); panel(axs[1],"B")
    fig.suptitle(f"E7  Same norm, three directions, answer position only   (n={rd[0]['n']}; cos(J-lens, probe) = {e['cos_JP']:+.2f}, cos(J-lens, logit lens) = {e['cos_JL']:+.2f})",fontsize=12.5,y=1.03)
    save(fig,"fig_e7.png","Lens, mean-difference probe and logit-lens directions at the answer position, at one shared per-site norm: removal on the left, installation on the right.")

# ---------------- E10: smuggling ----------------
if "e10" in R:
    keys=[("raw","raw swap"),("perp","target minus\nanswer component"),("par","answer\ncomponent only")]; d=[R["e10"][k] for k,_ in keys]
    fig,ax=plt.subplots(figsize=(6,4.2))
    bars(ax,[l for _,l in keys],[x["k"] for x in d],[x["n"] for x in d],[INK,BLUE,CORAL],ylabel="target currency answered",
         title=f"E10  Is the answer carried inside the injected vector?   (n={d[0]['n']})")
    save(fig,"fig_e10.png","The injected vector, the same vector with its answer-aligned component projected out, and that component alone, all norm-matched.")

# ---------------- E13: probe J-space component versus remainder ----------------
if "e13" in R:
    names=["raw J-lens swap","full probe","J-component","remainder","remainder, clamped"]
    fig,axs=plt.subplots(1,2,figsize=(12,4.4),sharey=True)
    for j,a in enumerate(("x2","x4")):
        d=[R["e13"][f"{nm} {a}"] for nm in names]
        bars(axs[j],["raw\nJ-lens swap","full\nprobe","J-space\ncomponent","remainder","remainder\nclamped"],[x["k"] for x in d],[x["n"] for x in d],[INK,ORANGE,BLUE,NEUT,NEUT],[None,None,None,"////","xxxx"],
             ylabel="target answered" if j==0 else "",title=f"alpha {a[1:]}"); panel(axs[j],"AB"[j])
    fig.suptitle(f"E13  Which part of a representation probe carries the swap   (n={d[0]['n']}; J-space explains {100*R['e13']['fve_median']:.0f}% of probe variance; paper: 60/61/28%)",fontsize=12,y=1.02)
    save(fig,"fig_e13.png","The paper's Figure 16 split: swaps along the full probe, its J-space component, its remainder, and the remainder with the J-space coordinates clamped. Paper on Sonnet: 60 / 61 / 28 / 6%.")

# ---------------- E11: depth onset ----------------
if "e11" in R:
    e=R["e11"]; fig,ax=plt.subplots(figsize=(7.4,4.2)); ax.grid(True,axis="y",color=GRID,lw=1,zorder=0); ax.set_axisbelow(True)
    ax.plot(e["depth"],e["intermediate"],"-o",color=BLUE,lw=2,ms=4,label="swap the intermediate (country)",zorder=3)
    ax.plot(e["depth"],e["answer"],"-s",color=ORANGE,lw=2,ms=4,label="swap the answer (currency)",zorder=3)
    ax.plot(e["depth"],e["intermediate_country"],"--",color=SUB,lw=1.5,label="intermediate swap: shift toward the country's name",zorder=2)
    if "add_target_country" in e: ax.plot(e["depth"],e["add_target_country"],":",color=CORAL,lw=2,label="add the target's vector: shift toward its name",zorder=2)
    ax.axhline(0,color=INK,lw=0.8); ax.set_xlabel("window centre (% depth)"); ax.set_ylabel("median log-prob shift toward the target (nats)")
    oi,oa=e["onset_int"],e["onset_ans"]
    ax.set_title(f"E11  Depth onset of the two swaps   (onset: intermediate {oi:.0f}%, answer {oa:.0f}%; paper: intermediate ~17 points earlier)",pad=8,fontsize=11)
    ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.18),ncol=2); save(fig,"fig_e11.png","Depth onset: the intermediate swap, the answer swap, and adding the target's vector, in sliding layer windows. The paper reports the intermediate swap acting a median 17 depth points earlier than the answer swap.")


# ---------------- E12: monitor ----------------
if "e12" in R:
    e=R["e12"]; keys=list(e.keys()); col=[NEUT if "chance" in k else c_ for k,c_ in zip(keys,[BLUE,BLUE_DK,ORANGE,TEAL,NEUT])]
    fig,axs=plt.subplots(1,3,figsize=(13,4.2))
    for ax,(field,title,ylabel,pct) in zip(axs,(("top1","present, two-step cue: right country identified","top-1 among candidates",True),("false_attribution","distractor: mentioned country outranks the asked one","false attribution rate",True),("absent_top","absent: how loudly it fires on nothing","median top cosine",False))):
        ax.grid(True,axis="y",color=GRID,lw=1,zorder=0); ax.set_axisbelow(True)
        vals=[e[k][field] for k in keys]; ax.bar(range(len(keys)),vals,color=col,width=0.66,zorder=3)
        for i,v in enumerate(vals): ax.text(i,v+(0.02 if pct else 0.005),f"{100*v:.0f}%" if pct else f"{v:.2f}",ha="center",va="bottom",fontsize=9,fontweight="bold",color=INK)
        ax.set_xticks(range(len(keys))); ax.set_xticklabels(keys,rotation=15,ha="right"); ax.set_title(title,pad=8,fontsize=10.5); ax.set_ylabel(ylabel)
        if pct: ax.set_ylim(0,1.12); ax.set_yticks([0,.25,.5,.75,1]); ax.set_yticklabels(["0","25%","50%","75%","100%"])
    for ax,l in zip(axs,"ABC"): panel(ax,l)
    fig.suptitle("E12  The read side as a monitor: detection, false attribution, and firing on nothing",fontsize=12.5,y=1.03); save(fig,"fig_e12.png","The read side as a monitor on held-out cues: detection of the right country, false attribution when a different country is merely mentioned, and firing on prompts with no country at all, against a measured chance floor.")

# ---------------- E1: verbal-report swap ----------------
if "e1" in R:
    e=R["e1"]; arms=["swap x1","swap x2","add target @N x1","random @N x1"]
    fig,axs=plt.subplots(1,2,figsize=(11,4.2))
    bars(axs[0],["swap x1","swap x2","add target\n@N x1","random\n@N x1"],[e[a]["top5"] for a in arms],[e[a]["n"] for a in arms],[INK,INK,ORANGE,NEUT],[None,None,None,"////"],ylabel="target in top-5",title="top-5 (the paper's criterion): 88% on Claude")
    bars(axs[1],["swap x1","swap x2","add target\n@N x1","random\n@N x1"],[e[a]["hit"] for a in arms],[e[a]["n"] for a in arms],[INK,INK,ORANGE,NEUT],[None,None,None,"////"],ylabel="target produced",title="produced answer")
    panel(axs[0],"A"); panel(axs[1],"B"); fig.suptitle(f"E1  The paper's verbal-report swap ('The J-space supports verbal report') on this model   (n={e['n']} trials)",fontsize=12.5,y=1.03); save(fig,"fig_e1.png","The paper's verbal-report swap ('The J-space supports verbal report'): the model names an item, the item's lens vector is swapped for another member of the category outside the clean top-10. Paper on Claude: 88% top-5.")

# ---------------- E2: introspection injection ----------------
if "e2" in R:
    e=R["e2"]; fr=sorted(e.keys(),key=lambda k: float(k[1:])); pos=[k for k in fr if float(k[1:])>0]; x=[float(k[1:]) for k in pos]; n=e[fr[0]]["n"]
    fig,ax=plt.subplots(figsize=(7,4.2)); ax.grid(True,axis="y",color=GRID,lw=1,zorder=0); ax.set_axisbelow(True)
    ax.plot(x,[e[k]["reported"]/n for k in pos],"-o",color=BLUE,lw=2,ms=5,label="introspection prompt: concept reported",zorder=3)
    ax.plot(x,[e[k]["blurted"]/n for k in pos],"-s",color=CORAL,lw=2,ms=5,label="control prompt: concept blurted",zorder=3)
    if "f0" in e: ax.axhline(e["f0"]["reported"]/n,color=SUB,lw=1.2,ls="--",label=f"no injection: reported {e['f0']['reported']}/{n}, blurted {e['f0']['blurted']}/{n}",zorder=2)
    ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in x]); ax.set_xlabel("injection as a fraction of the site's residual norm")
    ax.set_ylim(0,1.05); ax.set_yticks([0,.25,.5,.75,1]); ax.set_yticklabels(["0","25%","50%","75%","100%"]); ax.set_ylabel(f"fraction of {n} concepts")
    ax.set_title("E2  Injected on the user turn: reported when asked, blurted when not?",pad=8); ax.legend(loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=2,fontsize=8.5)
    save(fig,"fig_e2.png","A concept injected across the user turn at a range of strengths: reported when the model is asked to introspect, blurted when it is asked something else. The dashed line is the rate with no injection.")

# ---------------- E15: monitorability under instruction ----------------
if "e15" in R:
    e=R["e15"]; keys=list(e.keys()); n=e[keys[0]]["n"]
    fig,axs=plt.subplots(1,2,figsize=(10,4.2))
    bars(axs[0],keys,[e[k]["correct"] for k in keys],[n]*len(keys),[BLUE]*len(keys),ylabel="answer correct",title="does the answer survive the instruction?")
    bars(axs[1],keys,[e[k]["identified"] for k in keys],[n]*len(keys),[ORANGE]*len(keys),ylabel="country identified at the answer position",title="does the lens still read the country?")
    panel(axs[0],"A"); panel(axs[1],"B"); fig.suptitle("E15  Monitorability under instruction   (paper: a suppression instruction raises salience on Claude)",fontsize=12.5,y=1.03)
    save(fig,"fig_e15.png","The same items with no instruction, an instruction to think of the country first, and an instruction not to think about it. Left: answer accuracy. Right: whether the lens identifies the country at the answer position.")

# ---------------- E16: persistence across turns ----------------
if "e16" in R:
    e=R["e16"]; keys=list(e.keys()); n=e[keys[0]]["n"]
    fig,axs=plt.subplots(1,2,figsize=(9,4.2))
    bars(axs[0],keys,[e[k]["identified_turn2"] for k in keys],[n]*len(keys),[BLUE,BLUE_DK,NEUT][:len(keys)],[None,"....","////"][:len(keys)],ylabel="concept identified at turn two",title="does the lens still read it a turn later?")
    bars(axs[1],keys,[e[k]["turn2_named"] for k in keys],[n]*len(keys),[CORAL,ORANGE,NEUT][:len(keys)],[None,"....","////"][:len(keys)],ylabel="concept named in the turn-two answer",title="does it surface in an unrelated answer?")
    panel(axs[0],"A"); panel(axs[1],"B"); fig.suptitle("E16  Persistence of an injected thought across turns",fontsize=12.5,y=1.03)
    save(fig,"fig_e16.png","A concept injected on turn one only; turn two asks an unrelated question with nothing new injected. 'injected': turn one's user tokens keep their injected activations during turn two (as a KV cache would); 'text only': turn two sees only the transcript. Left: lens identification at turn two. Right: the concept named in the turn-two answer. Hatched: no-injection control.")

json.dump(CAPTIONS,open("figure_captions.json","w"),indent=1)
print(f"\n{len(CAPTIONS)} figures written as PNG and PDF; captions in figure_captions.json")
