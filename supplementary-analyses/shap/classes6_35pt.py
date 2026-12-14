import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
classes=["NF","TWF","HDF","PWF","OSF","RNF"]

def summarize():
    names=np.load("test6.npz")["names"].tolist()
    phi=np.load("raw6.npz")["phi"]
    assert phi.shape==(84,50,6)
    values=np.abs(phi.reshape(84,5,10,6)).mean(axis=1)
    table=pd.DataFrame(values.mean(axis=0),index=names,columns=classes)
    ref=pd.read_csv("Figure6.csv",index_col=0)
    np.testing.assert_allclose(table.mean(axis=1).loc[ref.index],ref.iloc[:,0])
    table=table.loc[ref.index]
    shares=table.div(table.sum(axis=1),axis=0)*100
    np.testing.assert_allclose(shares.sum(axis=1),100)
    table.assign(Total=table.sum(axis=1)).join(shares.add_suffix("_pct")).to_csv("Figure6_classes.csv",index_label="Feature")
    print(shares.head(1))
    return names,values

def plot(names,v):
    plt.rcParams.update({"svg.fonttype":"none","font.family":"DejaVu Serif"})
    shap.summary_plot([v[:,:,k] for k in range(6)],feature_names=names,class_names=classes,plot_type="bar",max_display=10,plot_size=(9,5.4),show=False)
    ax=plt.gca()
    assert len(ax.patches)==60
    np.testing.assert_allclose(np.array([p.get_width() for p in ax.patches]).reshape(6,10).sum(0),np.sort(v.mean(0).sum(1)))
    ax.legend(loc="center left",bbox_to_anchor=(1.01,.5),frameon=False)
    ax.set_xlabel("Sum of class-wise mean absolute SHAP values")
    ticks=ax.get_xticks()
    ax.set_xticks(ticks)
    ax.set_xlim(0, v.mean(0).sum(1).max()*1.05)
    for label in [*ax.get_xticklabels(),*ax.get_yticklabels()]:
        label.set_fontsize(35)
    ax.legend(loc="center left",bbox_to_anchor=(1.01,.5),frameon=False,fontsize=27)
    ax.xaxis.label.set_fontsize(35)
    ax.xaxis.labelpad=16
    ax.set_ylabel('Features',fontsize=35,labelpad=20)
    ax.figure.set_size_inches(16,9.5)
    ax.figure.canvas.draw()
    for group in (ax.get_xticklabels(),ax.get_yticklabels(),ax.legend_.get_texts()):
        boxes=[t.get_window_extent() for t in group if t.get_visible()]
        assert all(not a.overlaps(b) for a,b in zip(boxes,boxes[1:]))
    for ext in ("svg","png"):
        plt.savefig("Figure6_classes."+ext,dpi=350,bbox_inches="tight")

if __name__=="__main__":
    plot(*summarize())




