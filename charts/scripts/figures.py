"""Draw the publication figures from the CSV results."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[2]
DATA, FIG = ROOT/'modeling/results', ROOT/'charts/outputs'
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size':10, 'font.family':'DejaVu Sans',
                     'axes.spines.right':False, 'axes.spines.top':False,
                     'pdf.fonttype':42, 'axes.labelcolor':'#263e50',
                     'axes.titlesize':10, 'axes.titleweight':'semibold',
                     'axes.titlecolor':'#213d52', 'axes.edgecolor':'#aab7bc',
                     'xtick.color':'#395363', 'ytick.color':'#395363',
                     'xtick.labelsize':8.5, 'ytick.labelsize':8.5,
                     'legend.fontsize':8.5, 'axes.axisbelow':True})
teal, navy, rust = '#007f78', '#284767', '#a5552c'
plum, grid = '#7b517c', '#dbe4e7'
qcols = {'Q2':plum, 'Q3':navy}



def save(fig, name):
    fig.tight_layout(w_pad=2)
    fig.savefig(FIG/(name+'.pdf'), bbox_inches='tight')
    plt.close(fig)


d = pd.read_csv(DATA/'screening_budget.csv')
fig, ax = plt.subplots(figsize=(7.0,2.7))
ax.grid(axis='y', color=grid, lw=.65)
ax.plot(d.budget, d.hits, 'o-', color=teal, label='Descriptor LightGBM')
ax.plot(d.budget, d.expected_random, 's--', color=navy, label='Uniform random, expectation')
ax.axhline(27, ls=':', color='gray', lw=1)
ax.text(248, 27.8, '27 eligible near-targets', ha='right', size=9)
ax.set(xlabel='Number of file-03 labels inspected', ylabel='Cumulative hits with V < 1',
       ylim=(-1,31), xlim=(0,255))
ax.legend(frameon=False, loc='center right')
save(fig,'budget')

q3 = pd.read_csv(DATA/'Q3_scores.csv')
fig, axes = plt.subplots(1, 2, figsize=(7.0,2.6))
for fam, color in [('NO2',teal),('O3',navy),('FO2',rust)]:
    t = q3[q3.X==fam]
    axes[0].hist(t.proxy_z-t.teacher_z, bins=np.linspace(-.11,.11,41),
                 histtype='step', lw=1.4, label=fam,color=color)
axes[0].set(xlabel='Pairwise score minus teacher score',ylabel='Compositions per bin')
axes[0].legend(frameon=False, fontsize=8)
limits = [1,5,10,20,30,50,75,100]
teacher = q3.sort_values('teacher_z',kind='stable').id.to_numpy()
proxy = q3.sort_values('proxy_z',kind='stable').id.to_numpy()
shared = [len(set(teacher[:k]) & set(proxy[:k])) for k in limits]
axes[1].plot(limits, limits, '--',color='gray',lw=1,label='Perfect overlap')
axes[1].plot(limits, shared, 'o-',ms=3,color=teal,label='Q3 overlap')
axes[1].set(xlabel='Shortlist size',ylabel='Candidates in both lists')
axes[1].legend(frameon=False,fontsize=8)
save(fig,'projection')

d = pd.read_csv(DATA/'precision.csv')
fig, axes = plt.subplots(1,2,figsize=(7.0,2.65))
for q, col, marker in [('Q2',plum,'o'),('Q3',navy,'s')]:
    t = d[d.problem==q].sort_values('factor')
    axes[0].plot(t.factor,t.ties/t.legal,marker=marker,color=col,label=q,ms=4)
    axes[1].plot(t.factor,t.mean_feasible,marker=marker,color=col,label=q,ms=4)
for a in axes:
    a.set_xscale('log')
    a.set_xlabel('Fraction of sufficient penalty')
    a.set_xticks([.01,.03,.1,.3,1],['0.01','0.03','0.1','0.3','1'])
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(frameon=False,fontsize=8)
axes[0].set_ylabel('Legal states tied after rounding')
axes[1].set_ylabel('Feasible full-precision SA returns')
save(fig,'precision')

# The fitting data differ between composition prediction and optimisation.
fig, ax = plt.subplots(figsize=(7.25, 1.92))
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis('off')
tracks = [
    ('Q1', teal, .58, [('Train on 02', 'Grouped cation pairs'),
                       ('Select on 03', 'Error and top-50 yield'),
                       ('Predict file 04', '3,703 hidden rows')]),
    ('Q2 / Q3', navy, .10, [('Refit on 02 + 03', '15,225 labelled rows'),
                            ('Score 07 / 08', 'Full candidate grids'),
                            ('Build QUBOs', 'Project and minimise')])]
for name, colour, y, steps in tracks:
    ax.text(.002, y+.14, name, color=colour, weight='bold', va='center', fontsize=10)
    for j,(heading, detail) in enumerate(steps):
        x = .135 + .291*j
        ax.add_patch(FancyBboxPatch((x,y), .248,.29,
                     boxstyle='round,pad=0.006,rounding_size=.025',
                     facecolor='#f1f6f7', edgecolor=colour, linewidth=.9))
        ax.text(x+.124,y+.185,heading,ha='center',va='center',
                color=colour,weight='semibold',fontsize=9)
        ax.text(x+.124,y+.079,detail,ha='center',va='center',fontsize=8)
        if j < 2:
            ax.annotate('',(x+.283,y+.145),(x+.256,y+.145),
                        arrowprops=dict(arrowstyle='->', color=colour, lw=1))
save(fig,'workflow')

# Error dispersion within the three cation-pair folds and on the selection split.
data = pd.read_csv(DATA/'validation.csv')
fig, axes = plt.subplots(1,2,figsize=(7.2,2.5),sharey=True)
for ax, model in zip(axes, ['LightGBM','XGBoost']):
    part = data[data.model == model]
    for pos, tag in enumerate(['CV 1','CV 2','CV 3','File 03']):
        fold = part[part.fold == pos+1].set_index('physical')
        low, high = fold.loc[True,'mae'], fold.loc[False,'mae']
        ax.plot([low, high],[pos,pos],color='#b1c0c6',lw=2,zorder=1)
        ax.scatter(high,pos,marker='o',s=40,facecolor='white',edgecolor=navy,zorder=2)
        ax.scatter(low,pos,marker='D',s=32,color=teal,zorder=3)
    ax.set(yticks=range(4),yticklabels=['CV 1','CV 2','CV 3','File 03'],
           xlabel='Mean absolute error',xlim=(3.2,5.1),title=model)
    ax.grid(axis='x',color=grid)
axes[0].invert_yaxis()
axes[0].legend(handles=[
    Line2D([],[],marker='o',mfc='white',mec=navy,ls='none',label='Categorical'),
    Line2D([],[],marker='D',color=teal,ls='none',label='With descriptors')],
    loc='upper center',bbox_to_anchor=(1.08,-.35),ncol=2,frameon=False)
save(fig,'ablation')

# Equal axes expose the regression error in original violation units.
v = pd.read_csv(DATA/'03_validation_predictions.csv')
fig, axes = plt.subplots(1,2,figsize=(7.25,2.85),width_ratios=[1.15,1])
density = LinearSegmentedColormap.from_list('density',['#dfedec','#409d96','#164a54'])
h = axes[0].hexbin(v.V, v.V_hat, gridsize=35, extent=(0,95,0,95),
                    mincnt=1,cmap=density,norm=LogNorm(),linewidths=0)
axes[0].plot([0,95],[0,95],'--',lw=.9,color=rust)
axes[0].set(xlim=(0,95),ylim=(0,95),aspect='equal',xlabel='Public V',
            ylabel='Predicted V',title='Validation compositions')
cb=fig.colorbar(h,ax=axes[0],fraction=.047,pad=.04)
cb.set_label('Count',fontsize=8)
near = v.loc[v.V < 1,'V_hat'].sort_values().to_numpy()
axes[1].step(near,np.arange(1,len(near)+1)/len(near),where='post',color=teal,lw=1.7)
axes[1].plot(near,np.arange(1,len(near)+1)/len(near),'o',ms=2.5,color=teal)
axes[1].axvline(np.median(near),ls=':',color=navy)
axes[1].set(xlim=(0,1.05*max(near)),ylim=(0,1.05),xlabel='Predicted V',
            ylabel='Fraction at or below score',title='27 public near-targets')
axes[1].yaxis.set_major_formatter(PercentFormatter(1))
axes[1].grid(axis='y',color=grid)
save(fig,'validation')

# The same 529 hidden cation pairs occur in each of the seven anion families.
holdout = pd.read_csv(DATA/'04_predictions.csv')
groups = holdout.groupby('X').V_hat
assert (groups.size()==529).all()
quantiles = groups.quantile([.1,.5,.9]).unstack().sort_values(.5)
fig, ax = plt.subplots(figsize=(7.1,2.55))
for y,(family,row) in enumerate(quantiles.iterrows()):
    ax.hlines(y,row[.1],row[.9],lw=3,color='#add2d0')
    ax.plot(row[.5],y,'o',color=teal,ms=5.5)
    ax.plot(groups.min()[family],y,'|',color=rust,ms=9,mew=1.5)
ax.set(yticks=np.arange(len(quantiles)),yticklabels=quantiles.index,
       xlabel='Predicted violation on file 04')
ax.invert_yaxis()
ax.grid(axis='x',color=grid)
ax.legend(handles=[Line2D([],[],color='#add2d0',lw=3,label='10th–90th percentiles'),
                   Line2D([],[],marker='o',ls='none',color=teal,label='Median'),
                   Line2D([],[],marker='|',ls='none',color=rust,label='Minimum')],
          frameon=False,ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01))
save(fig,'holdout')

# Raw cross-block entries equal the centred A-B effects in the penalised QUBO.
fig, axes = plt.subplots(1,2,figsize=(7.1,3.12),layout='constrained')
mats=[]
for q in ['Q2','Q3']:
    matrix = pd.read_csv(DATA/f'{q}_matrix.csv',index_col=0)
    mats.append(matrix.iloc[:52,52:104])
span = max(np.abs(m.to_numpy()).max() for m in mats)
effects = LinearSegmentedColormap.from_list('interaction',[teal,'#f9f9f5',rust])
for ax, tab, title in zip(axes,mats,['Q2  |  Fixed anion','Q3  |  Three anions']):
    im=ax.imshow(tab.to_numpy(),vmin=-span,vmax=span,cmap=effects,
                 interpolation='nearest',aspect='equal')
    ticks=np.array([0,10,20,30,40,51])
    ax.set(xticks=ticks,xticklabels=[v[2:] for v in tab.columns[ticks]],
           yticks=ticks,yticklabels=[v[2:] for v in tab.index[ticks]],
           xlabel='B-site element',ylabel='A-site element',title=title)
    ax.scatter(tab.columns.get_loc('B_Ti'),tab.index.get_loc('A_Hf'),
               s=33,marker='s',facecolors='none',edgecolors='#172c3c',lw=1)
fig.colorbar(im,ax=axes,shrink=.8,label='A–B effect on log score')
fig.savefig(FIG/'interactions.pdf',bbox_inches='tight')
plt.close(fig)

# Select on the teacher score first, then look up the available public labels.
short = pd.read_csv(DATA/'shortlist_check.csv')
fig, axes = plt.subplots(1,2,figsize=(7.3,2.6),sharex=True)
for ax, q in zip(axes, ['Q2','Q3']):
    best = short[short.problem==q].sort_values('teacher_z')
    y = np.arange(len(best))
    for idx, row in enumerate(best.itertuples()):
        if np.isfinite(row.public_V):
            ax.plot([row.teacher_V,row.public_V],[idx,idx],lw=1.4,color='#b0bdc0')
            ax.plot(row.public_V,idx,'s',mfc='white',mec=rust,ms=5.2)
    ax.scatter(best.teacher_V,y,color=teal,s=26,zorder=3)
    names=[v+(' *' if hidden else '') for v,hidden in zip(best.formula,best.blind)]
    ax.set(yticks=y,yticklabels=names,xlabel='Violation',title=q+' full pool',
           ylim=(len(y)-.65,-.45))
    ax.grid(axis='x',color=grid)
axes[0].legend(handles=[Line2D([],[],marker='o',ls='none',color=teal,label='Teacher'),
                        Line2D([],[],marker='s',ls='none',mfc='white',mec=rust,
                               label='Public V')],
               ncol=2,frameon=False,loc='upper center',bbox_to_anchor=(1.15,-.34))
save(fig,'shortlist')

# The same seed identifies a run in each panel. Gaps use the unrounded score.
runs = pd.read_csv(DATA/'sa_runs.csv')
fig, axes = plt.subplots(1,2,figsize=(7.2,2.6))
for ax, field, label in zip(axes,['rate','gap'],['Feasible returns','Best feasible log-score gap']):
    for offset, q, marker in [(-.09,'Q2','o'),(.09,'Q3','s')]:
        values=runs[runs.problem==q].sort_values('seed')
        ax.scatter(np.arange(1,6)+offset,values[field],s=36,color=qcols[q],
                   marker=marker,label=q)
    ax.set(xticks=np.arange(1,6),xlim=(.6,5.4),xlabel='Seed index',
           ylabel=label)
    ax.grid(axis='y',color=grid)
axes[0].yaxis.set_major_formatter(PercentFormatter(1))
axes[0].set_ylim(.35,.66)
axes[1].set_ylim(-.025,.50)
axes[1].axhline(0,ls=':',lw=1,color='#84999c')
axes[0].legend(frameon=False,ncol=2,loc='upper center')
save(fig,'seeds')
